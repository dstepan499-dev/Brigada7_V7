#include <mpi.h>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

double integrand(double x) {
    return (x + 1) * (x + 1) / std::sqrt(std::log(x));
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, processes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);

    int count = 0;
    if (rank == 0 && argc == 2) {
        char* end = nullptr;
        const long parsed = std::strtol(argv[1], &end, 10);
        if (end != argv[1] && *end == '\0' && parsed > 0 &&
            parsed <= 1000000000L) {
            count = static_cast<int>(parsed);
        }
    }
    MPI_Bcast(&count, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (count == 0) {
        if (rank == 0) std::cerr << "Usage: integral N (1 to 1000000000)\n";
        MPI_Finalize();
        return 1;
    }

    std::vector<int> bounds;
    std::vector<double> partials;
    if (rank == 0) {
        bounds.resize(2 * static_cast<std::size_t>(processes));
        partials.resize(processes);
        int first = 0;
        for (int p = 0; p < processes; ++p) {
            const int length = count / processes + (p < count % processes);
            bounds[2LL * p] = first;
            first += length;
            bounds[2LL * p + 1] = first;
        }
    }

    int range[2];
    const double step = 4.0 / count;
    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    // A range contains the beginning and exclusive end on the common grid.
    MPI_Scatter(bounds.data(), 2, MPI_INT, range, 2, MPI_INT, 0, MPI_COMM_WORLD);
    double sum = 0;
    for (int i = range[0]; i < range[1]; ++i) {
        sum += integrand(3.0 + (i + 0.5) * step);
    }
    const double local = sum * step;
    MPI_Gather(&local, 1, MPI_DOUBLE, partials.data(), 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        double result = 0;
        for (double partial : partials) result += partial;
        const double elapsed = MPI_Wtime() - start;
        std::cout << "processes=" << processes << " N=" << count
                  << " integral=" << std::setprecision(15) << result
                  << " time_ms=" << 1000 * elapsed << '\n';
    }
    MPI_Finalize();
}
