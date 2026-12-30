cmake_minimum_required(VERSION 3.16)
project(tortoise CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    add_compile_options(/O2)
else()
    add_compile_options(-O3 -march=native -Wall -Wextra)
endif()

set(CORE_SOURCES
    src/board.cpp
    src/nnue.cpp
    src/search.cpp
)

add_executable(tortoise src/main.cpp ${CORE_SOURCES})
target_include_directories(tortoise PRIVATE src)

add_executable(tortoise-train src/train.cpp ${CORE_SOURCES})
target_include_directories(tortoise-train PRIVATE src)

add_executable(tortoise-match src/match.cpp ${CORE_SOURCES})
target_include_directories(tortoise-match PRIVATE src)
