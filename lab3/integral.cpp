#include <omp.h>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

double function(double x) {
    return (x + 1) * (x + 1) / std::sqrt(std::log(x));
}

double sequential(int n) {
    const double h = 4.0 / n;
    double sum = 0;
    for (int i = 0; i < n; ++i)
        sum += function(3.0 + (i + 1.0) * h);
    return sum * h;
}

double parallel(int n, int p) {
    const double h = 4.0 / n;
    double sum = 0;
    #pragma omp parallel for num_threads(p) reduction(+:sum)
    for (int i = 0; i < n; ++i)
        sum += function(3.0 + (i + 1.0) * h);
    return sum * h;
}

template<class Calculation>
double median_ms(Calculation calculate, double& value) {
    std::vector<double> times;
    for (int trial = 0; trial < 5; ++trial) {
        double start = omp_get_wtime();
        value = calculate();
        times.push_back(1000 * (omp_get_wtime() - start));
    }
    std::sort(times.begin(), times.end());
    return times[2];
}

int main() {
    int n;
    std::cout << "Number of subintervals: ";
    if (!(std::cin >> n) || n < 1) return 1;
    omp_set_dynamic(0);
    double reference, value;
    double base = median_ms([&]() { return sequential(n); }, reference);
    std::cout << std::fixed << std::setprecision(10)
              << "\nSequential: " << reference << "  ms: " << base
              << "\np   integral   ms   speedup   efficiency(%)\n";
    for (int p : {1, 2, 4, 8}) {
        int actual = 0;
        #pragma omp parallel num_threads(p)
        {
            #pragma omp single
            actual = omp_get_num_threads();
        }
        if (actual != p) {
            std::cerr << "Requested team unavailable: " << p << '\n';
            return 2;
        }
        double ms = median_ms([&]() { return parallel(n, p); }, value);
        std::cout << p << ' ' << std::setprecision(10) << value
                  << ' ' << std::setprecision(4) << ms;
        if (ms > 0)
            std::cout << ' ' << base / ms << ' ' << 100 * base / ms / p;
        std::cout << '\n';
        if (std::abs(value - reference) > 1e-9 * std::abs(reference))
            return 3;
    }
}
