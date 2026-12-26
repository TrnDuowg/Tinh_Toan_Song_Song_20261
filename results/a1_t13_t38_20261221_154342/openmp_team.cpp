#include <iostream>
#include <omp.h>
int main() {
    omp_set_dynamic(0);
    for (const int p : {1, 2, 4, 6, 8, 10, 12, 16}) {
        omp_set_num_threads(p);
        int team;
        #pragma omp parallel
        {
            #pragma omp single
            team = omp_get_num_threads();
        }
        std::cout << p << ' ' << team << '\n';
    }
}
