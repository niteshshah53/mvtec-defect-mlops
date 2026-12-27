cmake_minimum_required(VERSION 3.25)
project(defect_inspect LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(ONNXRUNTIME_ROOT "/opt/onnxruntime" CACHE PATH "Unpacked ONNX Runtime release")

find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc)
find_package(nlohmann_json REQUIRED)
find_library(ONNXRUNTIME_LIBRARY onnxruntime
             PATHS "${ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)

add_library(inspector inspector.cpp)
target_include_directories(inspector PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_include_directories(inspector SYSTEM PUBLIC "${ONNXRUNTIME_ROOT}/include"
                                                   ${OpenCV_INCLUDE_DIRS})
target_link_libraries(inspector PUBLIC "${ONNXRUNTIME_LIBRARY}" ${OpenCV_LIBS}
                                       nlohmann_json::nlohmann_json)
target_compile_options(inspector PUBLIC -Wall -Wextra -Wpedantic -Werror)

add_executable(defect-inspect main.cpp)
target_link_libraries(defect-inspect PRIVATE inspector)

enable_testing()
add_executable(resize-test resize_test.cpp)
target_link_libraries(resize-test PRIVATE inspector)
add_test(NAME resize COMMAND resize-test)
