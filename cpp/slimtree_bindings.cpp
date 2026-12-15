// slimtree_bindings.cpp
//
// Módulo pybind11 `_slimtree`: expõe a Slim-Tree da Arboretum (GBdI/ICMC-USP)
// para o Python, com contagem de cálculos de distância e de acessos a páginas.
//
// Tipos usados:
//   - FeatureVector: vetor de double com um identificador int32 (índice da imagem);
//   - VectorEvaluator: distância L2 ou L1 com contador de cálculos;
//   - CopyingMemoryPageManager: páginas em memória com a semântica do page
//     manager de disco (ver a observação na classe);
//   - stPlainDiskPageManager: páginas em arquivo (acessos a disco reais).

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <stack>

#include <arboretum/stPageManager.h>
#include <arboretum/stPlainDiskPageManager.h>
#include <arboretum/stSlimTree.h>

namespace py = pybind11;

// ---------------------------------------------------------------------------
// Objeto: vetor de características + id
// ---------------------------------------------------------------------------
class FeatureVector {
public:
    FeatureVector() : oid_(0), serialized_(nullptr) {}

    FeatureVector(int32_t oid, const double* data, size_t n)
        : oid_(oid), data_(data, data + n), serialized_(nullptr) {}

    ~FeatureVector() { delete[] serialized_; }

    FeatureVector(const FeatureVector&) = delete;
    FeatureVector& operator=(const FeatureVector&) = delete;

    int32_t GetOID() const { return oid_; }
    size_t size() const { return data_.size(); }
    const double* data() const { return data_.data(); }

    // Interface exigida pela Arboretum ---------------------------------------
    FeatureVector* Clone() { return new FeatureVector(oid_, data_.data(), data_.size()); }

    bool IsEqual(FeatureVector* other) {
        return oid_ == other->oid_ && data_ == other->data_;
    }

    u_int32_t GetSerializedSize() {
        return static_cast<u_int32_t>(sizeof(int32_t) + sizeof(double) * data_.size());
    }

    const unsigned char* Serialize() {
        if (serialized_ == nullptr) {
            serialized_ = new unsigned char[GetSerializedSize()];
            std::memcpy(serialized_, &oid_, sizeof(int32_t));
            std::memcpy(serialized_ + sizeof(int32_t), data_.data(), sizeof(double) * data_.size());
        }
        return serialized_;
    }

    void Unserialize(const unsigned char* buf, size_t datasize) {
        const size_t n = (datasize - sizeof(int32_t)) / sizeof(double);
        std::memcpy(&oid_, buf, sizeof(int32_t));
        data_.resize(n);
        std::memcpy(data_.data(), buf + sizeof(int32_t), sizeof(double) * n);
        delete[] serialized_;
        serialized_ = nullptr;
    }

private:
    int32_t oid_;
    std::vector<double> data_;
    unsigned char* serialized_;
};

// ---------------------------------------------------------------------------
// Avaliador de distância com contagem
// ---------------------------------------------------------------------------
enum class Metric { L2, L1 };

class VectorEvaluator {
public:
    VectorEvaluator() : metric_(Metric::L2), count_(0) {}
    explicit VectorEvaluator(Metric m) : metric_(m), count_(0) {}

    double GetDistance(FeatureVector& a, FeatureVector& b) {
        ++count_;
        const size_t n = a.size();
        const double* x = a.data();
        const double* y = b.data();
        double d = 0.0;
        if (metric_ == Metric::L2) {
            for (size_t i = 0; i < n; ++i) {
                const double t = x[i] - y[i];
                d += t * t;
            }
            return std::sqrt(d);
        }
        for (size_t i = 0; i < n; ++i) d += std::fabs(x[i] - y[i]);
        return d;
    }

    double GetDistance2(FeatureVector& a, FeatureVector& b) {
        const double d = GetDistance(a, b);
        return d * d;
    }

    void ResetStatistics() { count_ = 0; }
    uint64_t GetDistanceCount() const { return count_; }
    Metric metric() const { return metric_; }

private:
    Metric metric_;
    uint64_t count_;
};

// ---------------------------------------------------------------------------
// Page manager em memória com semântica de cópia
// ---------------------------------------------------------------------------
// Nesta versão da Arboretum, alguns trechos da stSlimTree (ex.: criação da
// raiz em Add) fazem `delete` na página em vez de `ReleasePage`. Isso funciona
// com o stPlainDiskPageManager, que entrega cópias das páginas, mas destrói a
// página guardada pelo stMemoryPageManager. Este gerenciador mantém as páginas
// em memória e, como o de disco, entrega cópias em GetPage/GetNewPage e grava
// de volta em WritePage. Cada GetPage conta como uma leitura de página.
class CopyingMemoryPageManager : public stPageManager {
public:
    explicit CopyingMemoryPageManager(u_int32_t pagesize)
        : page_size_(pagesize), header_(new stPage(pagesize, 0)) {
        header_->Clear();
        store_.emplace_back();  // posição 0 reservada ao cabeçalho
        ResetStatistics();
    }

    ~CopyingMemoryPageManager() override { delete header_; }

    bool IsEmpty() override { return store_.size() - 1 - free_.size() == 0; }

    stPage* GetHeaderPage() override {
        UpdateReadCounter();
        return header_;
    }

    void WriteHeaderPage(stPage*) override { UpdateWriteCounter(); }

    stPage* GetPage(u_int32_t pageid) override {
        if (pageid == 0) return GetHeaderPage();
        if (pageid >= store_.size()) return nullptr;
        UpdateReadCounter();
        stPage* p = new stPage(page_size_, pageid);
        std::memcpy(p->GetData(), store_[pageid].data(), page_size_);
        return p;
    }

    void ReleasePage(stPage* page) override {
        if (page != nullptr && page != header_) delete page;
    }

    stPage* GetNewPage() override {
        u_int32_t id;
        if (free_.empty()) {
            id = static_cast<u_int32_t>(store_.size());
            store_.emplace_back(page_size_, 0);
        } else {
            id = free_.top();
            free_.pop();
            std::fill(store_[id].begin(), store_[id].end(), 0);
        }
        stPage* p = new stPage(page_size_, id);
        p->Clear();
        return p;
    }

    void WritePage(stPage* page) override {
        UpdateWriteCounter();
        const u_int32_t id = page->GetPageID();
        if (page == header_ || id == 0 || id >= store_.size()) return;
        std::memcpy(store_[id].data(), page->GetData(), page_size_);
    }

    void DisposePage(stPage* page) override {
        free_.push(page->GetPageID());
        ReleasePage(page);
    }

    u_int32_t GetMinimumPageSize() override { return page_size_; }
    u_int32_t GetPageCount() override { return static_cast<u_int32_t>(store_.size()); }

private:
    u_int32_t page_size_;
    stPage* header_;
    std::vector<std::vector<unsigned char>> store_;
    std::stack<u_int32_t> free_;
};

using tTree = stSlimTree<FeatureVector, VectorEvaluator>;
using tResult = tTree::tResult;
using Clock = std::chrono::steady_clock;

static Metric parse_metric(const std::string& m) {
    if (m == "l2" || m == "L2" || m == "euclidean") return Metric::L2;
    if (m == "l1" || m == "L1" || m == "manhattan") return Metric::L1;
    throw std::invalid_argument("métrica desconhecida: " + m + " (use 'l2' ou 'l1')");
}

// ---------------------------------------------------------------------------
// Wrapper exposto ao Python
// ---------------------------------------------------------------------------
class SlimTree {
public:
    SlimTree(int dim, int page_size, const std::string& metric, const std::string& storage,
             const std::string& path)
        : dim_(dim), page_size_(page_size), metric_name_(metric), storage_(storage),
          build_seconds_(0.0) {
        if (dim <= 0) throw std::invalid_argument("dim deve ser positivo");
        const size_t obj_size = sizeof(int32_t) + sizeof(double) * static_cast<size_t>(dim);
        if (static_cast<size_t>(page_size) < 4 * obj_size + 64)
            throw std::invalid_argument("page_size pequeno demais para a dimensão: cabem menos de 4 objetos por nó");

        evaluator_ = std::make_unique<VectorEvaluator>(parse_metric(metric));
        if (storage == "memory") {
            pm_ = std::make_unique<CopyingMemoryPageManager>(static_cast<u_int32_t>(page_size));
        } else if (storage == "disk") {
            if (path.empty()) throw std::invalid_argument("storage='disk' exige um caminho (path)");
            pm_ = std::make_unique<stPlainDiskPageManager>(path.c_str(), static_cast<u_int32_t>(page_size));
        } else {
            throw std::invalid_argument("storage deve ser 'memory' ou 'disk'");
        }
        tree_ = std::make_unique<tTree>(pm_.get(), evaluator_.get());
    }

    ~SlimTree() {
        tree_.reset();  // a árvore precisa ser destruída antes do page manager
        pm_.reset();
    }

    void add(py::array_t<double, py::array::c_style | py::array::forcecast> X,
             py::array_t<int32_t, py::array::c_style | py::array::forcecast> ids) {
        auto x = X.unchecked<2>();
        auto id = ids.unchecked<1>();
        if (x.shape(1) != dim_) throw std::invalid_argument("dimensão dos vetores difere de dim");
        if (x.shape(0) != id.shape(0)) throw std::invalid_argument("vectors e ids com tamanhos diferentes");
        const py::ssize_t n = x.shape(0);
        const double* base = X.data();
        const int32_t* idp = ids.data();
        {
            py::gil_scoped_release release;
            const auto t0 = Clock::now();
            for (py::ssize_t i = 0; i < n; ++i) {
                FeatureVector obj(idp[i], base + i * dim_, static_cast<size_t>(dim_));
                tree_->Add(&obj);
            }
            build_seconds_ += std::chrono::duration<double>(Clock::now() - t0).count();
        }
        build_distance_count_ = evaluator_->GetDistanceCount();
        build_reads_ = pm_->GetReadCount();
        build_writes_ = pm_->GetWriteCount();
    }

    py::tuple knn(py::array_t<double, py::array::c_style | py::array::forcecast> q, int k) {
        check_query(q);
        if (k <= 0) throw std::invalid_argument("k deve ser positivo");
        FeatureVector sample(-1, q.data(), static_cast<size_t>(dim_));
        std::vector<int32_t> out_ids;
        std::vector<double> out_d;
        {
            py::gil_scoped_release release;
            tResult* r = tree_->NearestQuery(&sample, static_cast<u_int32_t>(k));
            collect(r, out_ids, out_d);
            delete r;
        }
        return py::make_tuple(to_array(out_ids), to_array(out_d));
    }

    py::tuple range(py::array_t<double, py::array::c_style | py::array::forcecast> q, double radius) {
        check_query(q);
        if (radius < 0) throw std::invalid_argument("raio deve ser não negativo");
        FeatureVector sample(-1, q.data(), static_cast<size_t>(dim_));
        std::vector<int32_t> out_ids;
        std::vector<double> out_d;
        {
            py::gil_scoped_release release;
            tResult* r = tree_->RangeQuery(&sample, radius);
            collect(r, out_ids, out_d);
            delete r;
        }
        return py::make_tuple(to_array(out_ids), to_array(out_d));
    }

    // k-NN em lote: devolve ids (n,k), distâncias (n,k) e, por consulta, cálculos
    // de distância, leituras de página e tempo (s). Posições vazias: id -1, dist inf.
    py::dict knn_batch(py::array_t<double, py::array::c_style | py::array::forcecast> Q, int k) {
        auto qa = Q.unchecked<2>();
        if (qa.shape(1) != dim_) throw std::invalid_argument("dimensão das consultas difere de dim");
        if (k <= 0) throw std::invalid_argument("k deve ser positivo");
        const py::ssize_t n = qa.shape(0);
        py::array_t<int32_t> ids({n, static_cast<py::ssize_t>(k)});
        py::array_t<double> dists({n, static_cast<py::ssize_t>(k)});
        py::array_t<int64_t> dc(n), reads(n);
        py::array_t<double> secs(n);
        int32_t* pid = ids.mutable_data();
        double* pd = dists.mutable_data();
        int64_t* pdc = dc.mutable_data();
        int64_t* prd = reads.mutable_data();
        double* ps = secs.mutable_data();
        const double* base = Q.data();
        {
            py::gil_scoped_release release;
            std::vector<int32_t> vi;
            std::vector<double> vd;
            for (py::ssize_t i = 0; i < n; ++i) {
                FeatureVector sample(-1, base + i * dim_, static_cast<size_t>(dim_));
                const uint64_t c0 = evaluator_->GetDistanceCount();
                const long r0 = pm_->GetReadCount();
                const auto t0 = Clock::now();
                tResult* r = tree_->NearestQuery(&sample, static_cast<u_int32_t>(k));
                ps[i] = std::chrono::duration<double>(Clock::now() - t0).count();
                pdc[i] = static_cast<int64_t>(evaluator_->GetDistanceCount() - c0);
                prd[i] = static_cast<int64_t>(pm_->GetReadCount() - r0);
                collect(r, vi, vd);
                delete r;
                for (int j = 0; j < k; ++j) {
                    const bool has = j < static_cast<int>(vi.size());
                    pid[i * k + j] = has ? vi[j] : -1;
                    pd[i * k + j] = has ? vd[j] : std::numeric_limits<double>::infinity();
                }
            }
        }
        py::dict out;
        out["ids"] = ids;
        out["dists"] = dists;
        out["distance_count"] = dc;
        out["page_reads"] = reads;
        out["seconds"] = secs;
        return out;
    }

    // Range em lote: listas de ids/distâncias por consulta + contadores.
    py::dict range_batch(py::array_t<double, py::array::c_style | py::array::forcecast> Q,
                         double radius) {
        auto qa = Q.unchecked<2>();
        if (qa.shape(1) != dim_) throw std::invalid_argument("dimensão das consultas difere de dim");
        const py::ssize_t n = qa.shape(0);
        std::vector<std::vector<int32_t>> all_ids(n);
        std::vector<std::vector<double>> all_d(n);
        py::array_t<int64_t> dc(n), reads(n);
        py::array_t<double> secs(n);
        int64_t* pdc = dc.mutable_data();
        int64_t* prd = reads.mutable_data();
        double* ps = secs.mutable_data();
        const double* base = Q.data();
        {
            py::gil_scoped_release release;
            for (py::ssize_t i = 0; i < n; ++i) {
                FeatureVector sample(-1, base + i * dim_, static_cast<size_t>(dim_));
                const uint64_t c0 = evaluator_->GetDistanceCount();
                const long r0 = pm_->GetReadCount();
                const auto t0 = Clock::now();
                tResult* r = tree_->RangeQuery(&sample, radius);
                ps[i] = std::chrono::duration<double>(Clock::now() - t0).count();
                pdc[i] = static_cast<int64_t>(evaluator_->GetDistanceCount() - c0);
                prd[i] = static_cast<int64_t>(pm_->GetReadCount() - r0);
                collect(r, all_ids[i], all_d[i]);
                delete r;
            }
        }
        py::list li, ld;
        for (py::ssize_t i = 0; i < n; ++i) {
            li.append(to_array(all_ids[i]));
            ld.append(to_array(all_d[i]));
        }
        py::dict out;
        out["ids"] = li;
        out["dists"] = ld;
        out["distance_count"] = dc;
        out["page_reads"] = reads;
        out["seconds"] = secs;
        return out;
    }

    void reset_stats() {
        evaluator_->ResetStatistics();
        pm_->ResetStatistics();
    }

    py::dict stats() {
        py::dict d;
        d["distance_count"] = evaluator_->GetDistanceCount();
        d["disk_reads"] = static_cast<int64_t>(pm_->GetReadCount());
        d["disk_writes"] = static_cast<int64_t>(pm_->GetWriteCount());
        d["height"] = tree_->GetHeight();
        d["nodes"] = static_cast<int64_t>(tree_->GetNodeCount());
        d["objects"] = static_cast<int64_t>(tree_->GetNumberOfObjects());
        d["pages"] = static_cast<int64_t>(pm_->GetPageCount());
        d["page_size"] = page_size_;
        d["dim"] = dim_;
        d["metric"] = metric_name_;
        d["storage"] = storage_;
        d["build_seconds"] = build_seconds_;
        d["build_distance_count"] = build_distance_count_;
        d["build_page_reads"] = static_cast<int64_t>(build_reads_);
        d["build_page_writes"] = static_cast<int64_t>(build_writes_);
        return d;
    }

    int dim() const { return dim_; }
    long size() { return tree_->GetNumberOfObjects(); }

private:
    void check_query(const py::array_t<double, py::array::c_style | py::array::forcecast>& q) const {
        if (q.ndim() != 1 || q.shape(0) != dim_)
            throw std::invalid_argument("consulta deve ser um vetor 1-D com tamanho dim");
    }

    static void collect(tResult* r, std::vector<int32_t>& ids, std::vector<double>& d) {
        ids.clear();
        d.clear();
        const unsigned int n = r->GetNumOfEntries();
        std::vector<std::pair<double, int32_t>> tmp;
        tmp.reserve(n);
        for (unsigned int i = 0; i < n; ++i) {
            auto& pair = (*r)[i];
            tmp.emplace_back(pair.GetDistance(), pair.GetObject()->GetOID());
        }
        std::stable_sort(tmp.begin(), tmp.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& p : tmp) {
            d.push_back(p.first);
            ids.push_back(p.second);
        }
    }

    template <class T>
    static py::array_t<T> to_array(const std::vector<T>& v) {
        py::array_t<T> a(static_cast<py::ssize_t>(v.size()));
        if (!v.empty()) std::memcpy(a.mutable_data(), v.data(), sizeof(T) * v.size());
        return a;
    }

    int dim_;
    int page_size_;
    std::string metric_name_;
    std::string storage_;
    double build_seconds_;
    uint64_t build_distance_count_ = 0;
    long build_reads_ = 0;
    long build_writes_ = 0;
    std::unique_ptr<VectorEvaluator> evaluator_;
    std::unique_ptr<stPageManager> pm_;
    std::unique_ptr<tTree> tree_;
};

PYBIND11_MODULE(_slimtree, m) {
    m.doc() = "Slim-Tree (Arboretum, GBdI/ICMC-USP) exposta via pybind11";
    py::class_<SlimTree>(m, "SlimTree")
        .def(py::init<int, int, const std::string&, const std::string&, const std::string&>(),
             py::arg("dim"), py::arg("page_size") = 4096, py::arg("metric") = "l2",
             py::arg("storage") = "memory", py::arg("path") = "")
        .def("add", &SlimTree::add, py::arg("vectors"), py::arg("ids"),
             "Insere os vetores (n, dim) com os ids (n,) na árvore.")
        .def("knn", &SlimTree::knn, py::arg("query"), py::arg("k"))
        .def("range", &SlimTree::range, py::arg("query"), py::arg("radius"))
        .def("knn_batch", &SlimTree::knn_batch, py::arg("queries"), py::arg("k"))
        .def("range_batch", &SlimTree::range_batch, py::arg("queries"), py::arg("radius"))
        .def("stats", &SlimTree::stats)
        .def("reset_stats", &SlimTree::reset_stats)
        .def_property_readonly("dim", &SlimTree::dim)
        .def("__len__", &SlimTree::size);
}
