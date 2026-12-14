import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALGORITHMS = ("Tapestry", "Ping-pong")
SCENARIOS = ("Стабильная сеть", "Регулярные отказы", "Массовый отказ")
SHORT = ("Стабильная", "Регулярные", "Массовый")
COLORS = ("#9a4315", "#285580")
LOOKUP_METRICS = (
    ("hops", "Хопы"),
    ("latency_ms", "Задержка, мс"),
    ("messages", "Сообщения на поиск"),
)
WINDOW = 24


def quantile(values, q):
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def stats(values):
    return {
        "mean": statistics.mean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0,
        "p95": quantile(values, 0.95),
    }


def recovery(timeline, shock):
    before = [row for row in timeline if shock - 72 <= row["second"] < shock]
    reference = 100 * sum(row["successes"] for row in before) / sum(row["count"] for row in before)
    threshold = reference - 1
    after = [row for row in timeline if row["second"] >= shock]
    if all(row["rate"] >= threshold for row in after[:2]):
        return {"seconds": 0, "reference": reference, "threshold": threshold, "drop": False}
    for first, second in zip(after, after[1:]):
        if first["rate"] >= threshold and second["rate"] >= threshold:
            return {"seconds": second["second"] + WINDOW - shock, "reference": reference,
                    "threshold": threshold, "drop": True}
    return {"seconds": None, "reference": reference, "threshold": threshold, "drop": True}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_results(folder):
    configuration = {k: int(v) for k, v in
                     (line.strip().split("=", 1) for line in (folder / "variant14.cfg").read_text().splitlines())}
    lookups, network, state_sizes = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in read_csv(folder / "lookups.csv"):
        key = (int(row.pop("scenario")), row.pop("algorithm"))
        lookups[key].append({name: int(value) for name, value in row.items()})
    for row in read_csv(folder / "network.csv"):
        network[int(row.pop("scenario"))].append({name: float(value) for name, value in row.items()})
    for row in read_csv(folder / "state_sizes.csv"):
        state_sizes[row["algorithm"]].append(int(row["entries"]))

    summaries, timelines = {}, {}
    for scenario in range(len(SCENARIOS)):
        for algorithm, prefix in zip(ALGORITHMS, ("tapestry", "ping")):
            key = (scenario, algorithm)
            rows = lookups[key]
            assert len(rows) == configuration["lookups"], key
            assert [(r["t_ms"], r["source"], r["owner"]) for r in rows] == [
                (r["t_ms"], r["source"], r["owner"]) for r in lookups[(scenario, "Tapestry")]
            ]
            active = network[scenario]
            good = [row for row in rows if row["success"]]
            assert good and all(row["owner_online"] for row in good), key
            summary = {field: stats([row[field] for row in good]) for field, _ in LOOKUP_METRICS}
            summary.update({
                "count": len(rows),
                "successes": len(good),
                "rate": 100 * len(good) / len(rows),
                "owner_offline": sum(not row["owner_online"] for row in rows),
                "owner_online_failures": sum(row["owner_online"] and not row["success"] for row in rows),
                "state": stats(state_sizes[algorithm]) if scenario == 0 else
                         stats([row[prefix + "_state"] for row in active]),
                "maintenance": 60 * sum(row[prefix + "_service"] for row in active) /
                               sum(row["active"] for row in active),
                "hop_counts": sorted(Counter(row["hops"] for row in good).items()),
            })
            bins = defaultdict(list)
            for row in rows:
                bins[(row["t_ms"] // 1000 // WINDOW) * WINDOW].append(row)
            timeline = []
            for start in range(0, configuration["duration_seconds"], WINDOW):
                window = bins[start]
                ok = [row for row in window if row["success"]]
                interval = active[start:start + WINDOW]
                point = {field: statistics.mean([row[field] for row in ok]) if ok else math.nan
                         for field, _ in LOOKUP_METRICS}
                point.update({
                    "second": start, "count": len(window), "successes": len(ok),
                    "rate": 100 * len(ok) / len(window),
                    "state": statistics.mean(row[prefix + "_state"] for row in interval),
                    "maintenance": 60 * sum(row[prefix + "_service"] for row in interval) /
                                   sum(row["active"] for row in interval),
                })
                timeline.append(point)
            if scenario:
                summary["recovery"] = recovery(timeline, configuration["shock_second"])
            summaries[key], timelines[key] = summary, timeline

    payload = [{"scenario": SCENARIOS[s], "algorithm": a, **row}
               for (s, a), row in summaries.items()]
    (folder / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = ["scenario", "algorithm", *list(next(iter(timelines.values()))[0])]
    with (folder / "timeline.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for (scenario, algorithm), timeline in timelines.items():
            writer.writerows({"scenario": scenario + 1, "algorithm": algorithm, **row} for row in timeline)
    return summaries, timelines, configuration


def decorate(axis, title):
    axis.set_title(title, fontsize=11, loc="left")
    axis.grid(axis="y", color="#dce4e4", linewidth=0.6)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)


def save(fig, path):
    fig.savefig(path, dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def group_bars(axis, title, scenarios, values, show_legend=False):
    for idx, (algorithm, color) in enumerate(zip(ALGORITHMS, COLORS)):
        points = [i + (idx - 0.5) * 0.34 for i in range(len(scenarios))]
        bars = axis.bar(points, values[idx], width=0.31, color=color, label=algorithm)
        axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    axis.set_xticks(range(len(scenarios)), scenarios)
    axis.margins(y=0.21)
    decorate(axis, title)
    if show_legend:
        axis.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.12), ncol=2)


def charts(folder, summary, timelines, cfg):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelcolor": "#232323",
                         "text.color": "#232323", "axes.titlesize": 11})
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6), layout="constrained")
    fields = [("rate", "Успешные поиски, %"), *LOOKUP_METRICS]
    for index, (axis, (field, title)) in enumerate(zip(axes.flat, fields)):
        values = [[summary[(s, a)][field] if field == "rate" else summary[(s, a)][field]["mean"]
                   for s in range(3)] for a in ALGORITHMS]
        group_bars(axis, title, SHORT, values, index == 0)
    save(fig, folder / "overview.png")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), layout="constrained")
    for s, axis in enumerate(axes):
        last_hop = max(hop for algorithm in ALGORITHMS for hop, _ in summary[(s, algorithm)]["hop_counts"])
        hops = range(last_hop + 1)
        for index, (algorithm, color) in enumerate(zip(ALGORITHMS, COLORS)):
            result = summary[(s, algorithm)]
            distribution = dict(result["hop_counts"])
            shares = [100 * distribution.get(hop, 0) / result["successes"] for hop in hops]
            positions = [hop + (index - 0.5) * 0.38 for hop in hops]
            axis.bar(positions, shares, width=0.36, color=color, label=algorithm)
        axis.set_xlabel("Число хопов")
        axis.set_ylabel("Доля среди успешных, %")
        axis.xaxis.get_major_locator().set_params(integer=True)
        decorate(axis, SCENARIOS[s])
    axes[0].legend(frameon=False)
    save(fig, folder / "hops.png")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8), layout="constrained")
    group_bars(axes[0], "Записей на узел", [SHORT[0]], [[summary[(0, a)]["state"]["mean"]] for a in ALGORITHMS], True)
    group_bars(axes[1], "Поддержка, сообщ./узел/мин", SHORT[1:],
               [[summary[(s, a)]["maintenance"] for s in (1, 2)] for a in ALGORITHMS])
    group_bars(axes[2], "Восстановление, с", SHORT[1:],
               [[summary[(s, a)]["recovery"]["seconds"] or 0 for s in (1, 2)] for a in ALGORITHMS])
    save(fig, folder / "state-recovery.png")

    for s in range(3):
        fig, axes = plt.subplots(3, 2, figsize=(9.5, 8), sharex=True, layout="constrained")
        fig.suptitle(SCENARIOS[s], fontsize=13)
        fields = [("rate", "Успех, %"), *LOOKUP_METRICS,
                  ("state", "Состояние, записей на узел"), ("maintenance", "Поддержка, сообщ./узел/мин")]
        for axis, (field, title) in zip(axes.flat, fields):
            for index, (algorithm, color) in enumerate(zip(ALGORITHMS, COLORS)):
                rows = timelines[(s, algorithm)]
                width = WINDOW * 0.44
                positions = [row["second"] + WINDOW / 2 + (index - 0.5) * width for row in rows]
                axis.bar(positions, [row[field] for row in rows], width=width, color=color, label=algorithm)
            if s:
                axis.axvline(cfg["shock_second"], color="#777777", linewidth=0.9, linestyle="--")
            decorate(axis, title)
        axes[0, 0].legend(frameon=False)
        axes[2, 0].set_xlabel("Время моделирования, с")
        axes[2, 1].set_xlabel("Время моделирования, с")
        save(fig, folder / f"timeline-{s + 1}.png")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    summary, timeline, cfg = write_results(root)
    charts(root, summary, timeline, cfg)
    for (s, a), row in summary.items():
        tail = f", repair {row['recovery']['seconds']} s" if s else ""
        print(f"{s + 1} {a}: {row['successes']}/{row['count']} ({row['rate']:.2f}%), "
              f"{row['hops']['mean']:.2f} hops, {row['latency_ms']['mean']:.2f} ms, "
              f"{row['messages']['mean']:.2f} messages{tail}")
