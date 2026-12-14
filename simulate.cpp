#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Node = int;
using NodeId = uint32_t;
using Snapshot = std::vector<uint8_t>;

struct Config {
    int nodes, failure_percent, lookups, duration_seconds, shock_second;
    int maintenance_seconds, exits_per_second, churn_downtime_seconds;
    int churn_pause_seconds, mass_downtime_seconds, timeout_ms, failed_hop_ms, seed;
};

Config read_config(const char* path) {
    std::ifstream input(path);
    std::map<std::string, int> values;
    for (std::string key, value; std::getline(input, key, '=') && std::getline(input, value);) {
        values.emplace(key, std::stoi(value));
    }
    const Config config{
        values.at("nodes"), values.at("failure_percent"), values.at("lookups"),
        values.at("duration_seconds"), values.at("shock_second"), values.at("maintenance_seconds"),
        values.at("exits_per_second"),
        values.at("churn_downtime_seconds"), values.at("churn_pause_seconds"),
        values.at("mass_downtime_seconds"), values.at("timeout_ms"), values.at("failed_hop_ms"),
        values.at("seed")};
    const int limit = config.nodes * config.failure_percent / 100;
    if (config.nodes < 20 || config.lookups < 1 || limit >= config.nodes - 16 || limit < 1 ||
        config.exits_per_second * config.churn_downtime_seconds > limit ||
        config.shock_second <= 60 || config.shock_second + config.mass_downtime_seconds + 60 >= config.duration_seconds ||
        config.maintenance_seconds < 1 || config.exits_per_second < 1 ||
        config.timeout_ms < 1 || config.failed_hop_ms < 1) {
        throw std::invalid_argument("Invalid simulation configuration");
    }
    return config;
}

int common_prefix(NodeId a, NodeId b) {
    return std::countl_zero(a ^ b) / 4;
}

int digit(NodeId id, int position) {
    return (id >> ((7 - position) * 4)) & 15;
}

constexpr size_t backup_count = 3;

struct State {
    std::array<std::array<Node, backup_count>, 128> table;
    std::vector<Node> peers;
};

struct Network {
    std::vector<NodeId> ids;
    std::vector<std::vector<int>> cost;
    std::vector<std::vector<Node>> baseline;
    std::vector<std::array<std::vector<Node>, 128>> ranked;

    explicit Network(const Config& cfg)
        : ids(cfg.nodes), cost(cfg.nodes, std::vector<int>(cfg.nodes)),
          baseline(cfg.nodes), ranked(cfg.nodes) {
        std::mt19937 rng(cfg.seed);
        for (auto& id : ids) id = rng();
        std::sort(ids.begin(), ids.end());
        if (std::adjacent_find(ids.begin(), ids.end()) != ids.end()) {
            throw std::runtime_error("Duplicate node IDs; choose another seed");
        }
        std::vector<std::array<int, 2>> points(cfg.nodes);
        for (auto& point : points) point = {int(rng() % 18), int(rng() % 18)};
        auto connect = [&](Node a, Node b) {
            if (a == b) return;
            baseline[a].push_back(b);
            baseline[b].push_back(a);
        };
        for (Node a = 0; a < cfg.nodes; ++a) {
            connect(a, (a + 1) % cfg.nodes);
            for (int extra = 0; extra < 3; ++extra) connect(a, rng() % cfg.nodes);
            for (Node b = 0; b < cfg.nodes; ++b) {
                if (a == b) continue;
                cost[a][b] = 3 + std::abs(points[a][0] - points[b][0]) + std::abs(points[a][1] - points[b][1]);
                const int prefix = common_prefix(ids[a], ids[b]);
                ranked[a][16 * prefix + digit(ids[b], prefix)].push_back(b);
            }
            auto closer = [&](Node x, Node y) { return std::pair(cost[a][x], x) < std::pair(cost[a][y], y); };
            for (auto& cell : ranked[a]) std::sort(cell.begin(), cell.end(), closer);
        }
        for (auto& edge : baseline) {
            std::sort(edge.begin(), edge.end());
            edge.erase(std::unique(edge.begin(), edge.end()), edge.end());
        }
    }

    Node owner(NodeId key) const {
        auto first = ids.begin(), last = ids.end();
        for (int level = 0; level < 8 && last - first > 1; ++level) {
            const int desired = digit(key, level);
            const auto select = [level](NodeId id) { return digit(id, level); };
            auto next = std::lower_bound(first, last, desired,
                                         [&](NodeId id, int value) { return select(id) < value; });
            if (next == last) next = first;
            first = next;
            last = std::upper_bound(first, last, select(*first),
                                    [&](int value, NodeId id) { return value < select(id); });
        }
        assert(last - first == 1);
        return Node(first - ids.begin());
    }

    State state(Node a, const Snapshot& active) const {
        State state;
        for (size_t slot = 0; slot < state.table.size(); ++slot) {
            auto& routes = state.table[slot];
            routes.fill(-1);
            size_t kept = 0;
            for (Node candidate : ranked[a][slot]) {
                if (!active[candidate]) continue;
                routes[kept++] = candidate;
                state.peers.push_back(candidate);
                if (kept == routes.size()) break;
            }
        }
        std::sort(state.peers.begin(), state.peers.end());
        return state;
    }
};

struct Query {
    int when;
    Node origin;
    NodeId key;
};

struct Result {
    bool found{};
    int hops{};
    int latency{};
    int messages{};
};

Result flood(const Network& net, const Snapshot& active, Node source, Node owner, int timeout) {
    if (source == owner) return {true, 0, 0, 0};
    std::vector<int> arrival(active.size(), timeout);
    std::vector<int> hops(active.size());
    std::priority_queue<std::pair<int, Node>, std::vector<std::pair<int, Node>>, std::greater<>> queue;
    arrival[source] = 0;
    queue.emplace(0, source);
    Result result{false, 0, timeout, 0};
    int stop = timeout;
    while (!queue.empty()) {
        const auto [time, a] = queue.top();
        queue.pop();
        if (time >= stop) break;
        if (time != arrival[a]) continue;
        if (a == owner) {
            if (2 * time < timeout) {
                stop = 2 * time;
                result.found = true;
                result.hops = hops[a];
                result.latency = stop;
                result.messages += hops[a];
            }
            continue;
        }
        result.messages += int(net.baseline[a].size()) - (a != source);
        for (Node b : net.baseline[a]) {
            const int next = time + net.cost[a][b];
            if (active[b] && next < arrival[b] && next < stop) {
                arrival[b] = next;
                hops[b] = hops[a] + 1;
                queue.emplace(next, b);
            }
        }
    }
    return result;
}

Result tapestry(const Network& net, const Snapshot& active, const std::vector<State>& states,
                Node source, Node owner, const Config& cfg) {
    Node at = source;
    int elapsed = 0, return_time = 0, hops = 0, messages = 0;
    while (at != owner && elapsed < cfg.timeout_ms) {
        const auto depth = common_prefix(net.ids[at], net.ids[owner]);
        const auto& routes = states[at].table[16 * depth + digit(net.ids[owner], depth)];
        Node chosen = -1;
        for (Node candidate : routes) {
            if (candidate < 0 || elapsed >= cfg.timeout_ms) break;
            ++messages;
            if (active[candidate]) {
                chosen = candidate;
                break;
            }
            elapsed += cfg.failed_hop_ms;
        }
        if (chosen < 0) break;
        const int link = net.cost[at][chosen];
        elapsed += link;
        return_time += link;
        assert(common_prefix(net.ids[chosen], net.ids[owner]) > depth);
        at = chosen;
        ++hops;
    }
    const bool found = at == owner && elapsed + return_time < cfg.timeout_ms;
    return {found, found ? hops : 0, found ? elapsed + return_time : cfg.timeout_ms, messages + (found ? hops : 0)};
}

class Membership {
    const Config& cfg;
    std::mt19937 rng;
    std::vector<int> wake;

    void fail(int second, int count, int downtime) {
        for (int i = 0; i < count; ++i) {
            std::uniform_int_distribution<int> random_node(0, cfg.nodes - 1);
            Node node;
            do { node = random_node(rng); } while (wake[node] > second);
            wake[node] = second + downtime;
        }
    }

public:
    Membership(const Config& cfg, int scenario) : cfg(cfg), rng(cfg.seed + scenario * 100), wake(cfg.nodes) {}

    Snapshot at(int scenario, int second) {
        const int burst = cfg.nodes * cfg.failure_percent / 100;
        if (second == cfg.shock_second && scenario == 1) {
            std::fill(wake.begin(), wake.end(), second);
            fail(second, burst, cfg.churn_pause_seconds);
        } else if (second == cfg.shock_second && scenario == 2) {
            fail(second, burst, cfg.mass_downtime_seconds);
        } else if (scenario == 1 && second > 0 &&
                   (second < cfg.shock_second || second > cfg.shock_second + cfg.churn_pause_seconds)) {
            fail(second, cfg.exits_per_second, cfg.churn_downtime_seconds);
        }
        Snapshot active(cfg.nodes);
        std::transform(wake.begin(), wake.end(), active.begin(), [second](int end) { return end <= second; });
        assert(std::count(active.begin(), active.end(), 0) <= burst);
        return active;
    }
};

int refresh(const Network& net, const Config& cfg, const Snapshot& active,
            std::vector<State>& states, bool initial) {
    int total = 0;
    for (Node a = 0; a < cfg.nodes; ++a) {
        if (!active[a]) continue;
        State next = net.state(a, active);
        const State& old = states[a];
        if (!initial) {
            for (const auto& routes : old.table) {
                if (routes.front() >= 0) total += 1 + active[routes.front()];
            }
            for (Node peer : next.peers) {
                if (!std::binary_search(old.peers.begin(), old.peers.end(), peer)) total += 2;
            }
        }
        states[a] = std::move(next);
    }
    return total;
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: simulate CONFIG OUTPUT_DIRECTORY\n";
        return 2;
    }
    const Config cfg = read_config(argv[1]);
    const Network net(cfg);
    std::mt19937 rng(cfg.seed + 1);
    std::uniform_int_distribution<int> time(0, cfg.duration_seconds * 1000 - 1);
    std::uniform_int_distribution<int> node(0, cfg.nodes - 1);
    std::vector<Query> queries;
    for (int n = 0; n < cfg.lookups; ++n) queries.push_back({time(rng), node(rng), NodeId(rng())});
    std::stable_sort(queries.begin(), queries.end(), [](const Query& a, const Query& b) { return a.when < b.when; });
    const auto output = std::filesystem::path(argv[2]);
    std::filesystem::create_directories(output);
    std::ofstream results(output / "lookups.csv"), ticks(output / "network.csv"), stable(output / "state_sizes.csv");
    if (!results || !ticks || !stable) throw std::runtime_error("Cannot write result files");
    results << "scenario,algorithm,t_ms,source,owner,owner_online,success,hops,latency_ms,messages\n";
    ticks << "scenario,second,active,tapestry_service,ping_service,tapestry_state,ping_state\n";
    stable << "algorithm,node,entries\n";
    std::vector<int> flood_sizes;
    for (const auto& neighbors : net.baseline) flood_sizes.push_back(neighbors.size());
    const int total_baseline = std::accumulate(flood_sizes.begin(), flood_sizes.end(), 0);
    for (int scenario = 0; scenario < 3; ++scenario) {
        Membership membership(cfg, scenario);
        std::vector<State> states(cfg.nodes);
        size_t next = 0;
        std::array<int, 2> successes{};
        for (int second = 0; second < cfg.duration_seconds; ++second) {
            const Snapshot active = membership.at(scenario, second);
            int maintenance = 0;
            if (second % cfg.maintenance_seconds == 0) {
                maintenance = refresh(net, cfg, active, states, second == 0);
            }
            int online = 0, tapestry_entries = 0, ping_entries = 0;
            for (Node a = 0; a < cfg.nodes; ++a) {
                if (!active[a]) continue;
                ++online;
                tapestry_entries += states[a].peers.size();
                ping_entries += flood_sizes[a];
                if (scenario == 0 && second == 0) {
                    stable << "Tapestry," << a << ',' << states[a].peers.size() << "\n";
                    stable << "Ping-pong," << a << ',' << flood_sizes[a] << "\n";
                }
            }
            ticks << scenario << ',' << second << ',' << online << ',' << maintenance << ",0,"
                  << double(tapestry_entries) / online << ',' << double(ping_entries) / online << '\n';
            if (scenario == 0) assert(ping_entries == total_baseline && online == cfg.nodes);
            while (next < queries.size() && queries[next].when / 1000 == second) {
                const auto& query = queries[next++];
                Node source = query.origin;
                while (!active[source]) source = (source + 1) % cfg.nodes;
                const Node owner = net.owner(query.key);
                const std::array<Result, 2> sample{
                    tapestry(net, active, states, source, owner, cfg),
                    flood(net, active, source, owner, cfg.timeout_ms)};
                for (int i = 0; i < 2; ++i) {
                    const auto& row = sample[i];
                    assert(!row.found || (active[owner] && row.latency < cfg.timeout_ms && row.messages >= 2 * row.hops));
                    successes[i] += row.found;
                    results << scenario << ',' << (i == 0 ? "Tapestry" : "Ping-pong") << ',' << query.when
                            << ',' << source << ',' << owner << ',' << int(active[owner]) << ',' << row.found
                            << ',' << row.hops << ',' << row.latency << ',' << row.messages << '\n';
                }
            }
        }
        assert(next == queries.size());
        if (scenario == 0) assert(successes[0] == cfg.lookups && successes[1] == cfg.lookups);
        std::cout << "Experiment " << scenario + 1 << ": " << next << " lookups; Tapestry "
                  << successes[0] << " successful; ping-pong " << successes[1] << " successful\n" << std::flush;
    }
}
