#include "common/timer.hpp"
#include <iostream>
#include <limits>
int main() {
    double smallest = 1000.0;
    for (int i = 0; i < 100000; ++i) {
        const auto start = timer::now();
        const double delta = timer::elapsed_ms(start, timer::now());
        if (delta > 0 && delta < smallest) smallest = delta;
    }
    std::cout << smallest << " " << std::numeric_limits<long double>::digits;
}
