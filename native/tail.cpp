#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>
// Reads costs in basis points from stdin.
int main(int argc, char** argv) {
    const double alpha = argc > 1 ? std::stod(argv[1]) : 0.9;
    if (!(alpha >= 0 && alpha < 1)) return 2;
    std::vector<double> costs;
    double value;
    while (std::cin >> value) {
        if (!std::isfinite(value)) return 2;
        costs.push_back(value);
    }
    if (costs.empty() || !std::cin.eof()) return 2;
    std::sort(costs.rbegin(), costs.rend());
    double mass = costs.size() * (1 - alpha), total = 0;
    for (size_t i=0; i<costs.size(); ++i)
        total += costs[i] * std::clamp(mass-static_cast<double>(i), 0.0, 1.0);
    std::cout.precision(15);
    std::cout << total/mass << '\n';
}
