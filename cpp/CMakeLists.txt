# Compila a Arboretum como biblioteca estática e o módulo pybind11 `_slimtree`.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(ARBORETUM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../arboretum" CACHE PATH "Pasta raiz da Arboretum")
set(ARB_SRC "${ARBORETUM_DIR}/src/arboretum")

# Mesma lista de fontes do Makefile original da Arboretum.
set(ARBORETUM_SOURCES
  CStorage stCellId stCompress stCountingTree stDBMNode stDiskPageManager
  stDummyNode stGHNode stGnuplot stGnuplot3D stLevelDiskAccess
  stListPriorityQueue stMMNode stMNode stMemoryPageManager stPage
  stPlainDiskPageManager stPointSet stResult stSeqNode stSlimNode
  stStructUtils stTreeInformation stUtil stVPNode stDFNode stMetricHistogram)
list(TRANSFORM ARBORETUM_SOURCES PREPEND "${ARB_SRC}/")
list(TRANSFORM ARBORETUM_SOURCES APPEND ".cpp")

add_library(arboretum STATIC ${ARBORETUM_SOURCES})
target_include_directories(arboretum PUBLIC "${ARBORETUM_DIR}/src/include")
# Código legado: silencia avisos que não são nossos.
target_compile_options(arboretum PRIVATE -w -fno-strict-aliasing)

find_package(Python COMPONENTS Interpreter Development.Module)
if(NOT Python_Development.Module_FOUND)
  message(FATAL_ERROR
    "Headers de desenvolvimento do Python não encontrados (Python.h).\n"
    "Instale-os e recompile:\n"
    "  sudo apt install python3-dev   (ou python3.X-dev, para a sua versão)\n"
    "  rm -rf build && pip install -e \".[test]\"")
endif()
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_slimtree slimtree_bindings.cpp)
target_link_libraries(_slimtree PRIVATE arboretum)
# Os headers da Arboretum geram muitos avisos; mantemos só os erros.
target_compile_options(_slimtree PRIVATE -w -fno-strict-aliasing)

if(SKBUILD)
  install(TARGETS _slimtree DESTINATION slimlens)
else()
  # Build manual (cmake -B build): copia o módulo para src/slimlens.
  add_custom_command(TARGET _slimtree POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:_slimtree>
            "${CMAKE_CURRENT_SOURCE_DIR}/../src/slimlens/")
endif()
