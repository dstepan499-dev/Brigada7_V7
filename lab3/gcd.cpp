#include <omp.h>
#include <array>
#include <climits>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

struct Task { int a, b; };
struct Result { size_t id; long long gcd; };
struct Channel {
    omp_lock_t lock;
    Result slot{};
    bool full = false, done = false;
};

long long gcd(long long a, long long b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        long long r = a % b;
        a = b;
        b = r;
    }
    return a;
}

void compute(const std::vector<Task>& tasks, size_t& next, Channel& c) {
    for (;;) {
        size_t id;
        #pragma omp critical(input_pool)
        {
            id = next;
            if (next < tasks.size()) ++next;
        }
        if (id == tasks.size()) break;
        Result result{id + 1, gcd(tasks[id].a, tasks[id].b)};
        bool sent = false;
        while (!sent) {
            omp_set_lock(&c.lock);
            if (!c.full) {
                c.slot = result;
                c.full = sent = true;
            }
            omp_unset_lock(&c.lock);
        }
    }
    omp_set_lock(&c.lock);
    c.done = true;
    omp_unset_lock(&c.lock);
}

void write_results(Channel& c, int node, std::ofstream& out) {
    std::array<Result, 3> batch;
    size_t count = 0;
    bool finished = false;
    while (!finished) {
        omp_set_lock(&c.lock);
        if (c.full) {
            batch[count++] = c.slot;
            c.full = false;
        }
        finished = c.done;
        omp_unset_lock(&c.lock);
        if (count == batch.size() || (finished && count > 0)) {
            std::ostringstream block;
            for (size_t i = 0; i < count; ++i)
                block << batch[i].id << ' ' << batch[i].gcd << '\n';
            #pragma omp critical(output_file)
            {
                out << block.str();
                std::cout << "node " << node << ": batch " << count << '\n';
            }
            count = 0;
        }
    }
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: gcd input.txt output.txt pairs\n";
        return 1;
    }
    int pairs;
    char extra;
    std::istringstream arg(argv[3]);
    if (!(arg >> pairs) || (arg >> extra) || pairs < 1 ||
        pairs > INT_MAX / 2) return 1;
    std::ifstream in(argv[1]);
    if (!in) return 1;
    std::vector<Task> tasks;
    in >> std::ws;
    while (!in.eof()) {
        Task t;
        if (!(in >> t.a >> t.b)) return 1;
        tasks.push_back(t);
        in >> std::ws;
    }
    in.close();
    std::ofstream out(argv[2]);
    if (!out) return 1;
    std::vector<Channel> channels(pairs);
    for (auto& c : channels) omp_init_lock(&c.lock);
    size_t next = 0;
    bool available = true;
    omp_set_dynamic(0);
    #pragma omp parallel num_threads(2 * pairs)
    {
        int tid = omp_get_thread_num();
        if (omp_get_num_threads() != 2 * pairs) {
            #pragma omp single
            available = false;
        } else if (tid % 2 == 0) {
            compute(tasks, next, channels[tid / 2]);
        } else {
            write_results(channels[tid / 2], tid / 2 + 1, out);
        }
    }
    for (auto& c : channels) omp_destroy_lock(&c.lock);
    out.close();
    if (!available) std::cerr << "Requested team unavailable\n";
    return available && out ? 0 : 2;
}
