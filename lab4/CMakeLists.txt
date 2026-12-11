cmake_minimum_required(VERSION 3.20)
project(Lab4 LANGUAGES CXX)

# MS-MPI SDK may be extracted into a user directory without a system install.
set(user_mpi_sdk "$ENV{LOCALAPPDATA}/Microsoft/MSMPI-SDK")
if(WIN32 AND EXISTS "${user_mpi_sdk}/Include/mpi.h" AND NOT DEFINED ENV{MSMPI_INC})
    set(ENV{MSMPI_INC} "${user_mpi_sdk}/Include")
    set(ENV{MSMPI_LIB64} "${user_mpi_sdk}/Lib/x64")
    set(ENV{MSMPI_LIB32} "${user_mpi_sdk}/Lib/x86")
endif()

find_package(MPI REQUIRED COMPONENTS CXX)

foreach(program IN ITEMS integral matvec)
    add_executable(${program} ${program}.cpp)
    target_compile_features(${program} PRIVATE cxx_std_17)
    target_link_libraries(${program} PRIVATE MPI::MPI_CXX)
endforeach()
