#include <mpi.h>
#include <algorithm>
#include <climits>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string_view>
#include <vector>

int dimension(const char* text) {
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value <= 0 || value >= INT_MAX) return 0;
    return static_cast<int>(value);
}

void multiply_tile(const std::vector<double>& tile, const std::vector<double>& segment,
                   std::vector<double>& partial, int width) {
    for (std::size_t row = 0; row < partial.size(); ++row) {
        for (int column = 0; column < width; ++column) {
            partial[row] += tile[row * width + column] * segment[column];
        }
    }
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, processes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);

    int config[4]{};
    if (rank == 0 && (argc == 4 || argc == 5)) {
        const std::string_view mode(argv[3]);
        if ((mode == "ones" || mode == "random") &&
            (argc == 4 || std::string_view(argv[4]) == "--quiet")) {
            config[0] = dimension(argv[1]);
            config[1] = dimension(argv[2]);
            config[2] = mode == "ones";
            config[3] = argc == 5;
        }
    }
    MPI_Bcast(config, 4, MPI_INT, 0, MPI_COMM_WORLD);
    const int rows = config[0], columns = config[1];
    if (rows == 0 || columns == 0) {
        if (rank == 0) std::cerr << "Usage: matvec rows columns ones|random [--quiet]\n";
        MPI_Finalize();
        return 1;
    }

    int grid[2]{}, periods[2]{};
    MPI_Dims_create(processes, 2, grid);
    const int height = (rows - 1) / grid[0] + 1;
    const int width = (columns - 1) / grid[1] + 1;
    const long long padded_rows = 1LL * height * grid[0];
    const long long padded_columns = 1LL * width * grid[1];
    if (padded_rows > INT_MAX || padded_columns > INT_MAX ||
        padded_rows * padded_columns > INT_MAX) {
        if (rank == 0) std::cerr << "Padded matrix exceeds the MPI int count limit\n";
        MPI_Finalize();
        return 1;
    }
    const int stride = static_cast<int>(padded_columns);

    MPI_Comm cart, row_comm, column_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, grid, periods, 0, &cart);
    int coords[2];
    MPI_Cart_coords(cart, rank, 2, coords);
    int keep_columns[2]{0, 1}, keep_rows[2]{1, 0};
    MPI_Cart_sub(cart, keep_columns, &row_comm);
    MPI_Cart_sub(cart, keep_rows, &column_comm);

    MPI_Datatype block, block_at_element, vector_segment;
    MPI_Type_vector(height, width, stride, MPI_DOUBLE, &block);
    MPI_Type_create_resized(block, 0, sizeof(double), &block_at_element);
    MPI_Type_commit(&block_at_element);
    MPI_Type_free(&block);
    MPI_Type_contiguous(width, MPI_DOUBLE, &vector_segment);
    MPI_Type_commit(&vector_segment);

    std::vector<double> matrix, input, result, received;
    std::vector<int> counts, offsets, row_offsets;
    if (rank == 0) {
        matrix.resize(static_cast<std::size_t>(padded_rows * padded_columns));
        input.resize(stride);
        result.resize(static_cast<std::size_t>(padded_rows));
        received.resize(height);
        counts.assign(processes, 1);
        offsets.resize(processes);
        row_offsets.resize(processes);

        std::mt19937 generator(7);
        std::uniform_int_distribution<int> values(-9, 9);
        for (int i = 0; i < columns; ++i) input[i] = config[2] ? 1 : values(generator);
        for (int row = 0; row < rows; ++row) {
            for (int column = 0; column < columns; ++column) {
                matrix[static_cast<std::size_t>(row) * stride + column] =
                    config[2] ? 1 : values(generator);
            }
        }
        for (int p = 0; p < processes; ++p) {
            int position[2];
            MPI_Cart_coords(cart, p, 2, position);
            row_offsets[p] = position[0] * height;
            offsets[p] = row_offsets[p] * stride + position[1] * width;
        }
    }

    std::vector<double> tile(height * width), segment(width), partial(height);
    int zero_coord = 0, row_root, column_root;
    MPI_Cart_rank(row_comm, &zero_coord, &row_root);
    MPI_Cart_rank(column_comm, &zero_coord, &column_root);

    MPI_Barrier(MPI_COMM_WORLD);
    const double start = MPI_Wtime();
    MPI_Scatterv(matrix.data(), counts.data(), offsets.data(), block_at_element,
                 tile.data(), height * width, MPI_DOUBLE, 0, cart);
    // The top row distributes segments, then each column broadcasts its segment.
    if (coords[0] == 0) {
        MPI_Scatter(input.data(), 1, vector_segment, segment.data(), width,
                    MPI_DOUBLE, row_root, row_comm);
    }
    MPI_Bcast(segment.data(), width, MPI_DOUBLE, column_root, column_comm);
    multiply_tile(tile, segment, partial, width);

    constexpr int result_tag = 0;
    if (rank == 0) {
        std::copy(partial.begin(), partial.end(), result.begin());
        // Ranks correspond to the stored block offsets because reorder is disabled.
        for (int p = 1; p < processes; ++p) {
            MPI_Recv(received.data(), height, MPI_DOUBLE, p, result_tag,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            for (int row = 0; row < height; ++row) {
                result[row_offsets[p] + row] += received[row];
            }
        }
        const double elapsed = MPI_Wtime() - start;
        std::cout << "processes=" << processes << " grid=" << grid[0] << 'x' << grid[1]
                  << " matrix=" << rows << 'x' << columns
                  << " time_ms=" << std::setprecision(8) << 1000 * elapsed << '\n';
        if (!config[3]) {
            std::cout << "result:";
            for (int row = 0; row < rows; ++row) std::cout << ' ' << result[row];
            std::cout << '\n';
        }
    } else {
        MPI_Send(partial.data(), height, MPI_DOUBLE, 0, result_tag, MPI_COMM_WORLD);
    }

    MPI_Type_free(&vector_segment);
    MPI_Type_free(&block_at_element);
    MPI_Comm_free(&column_comm);
    MPI_Comm_free(&row_comm);
    MPI_Comm_free(&cart);
    MPI_Finalize();
}
