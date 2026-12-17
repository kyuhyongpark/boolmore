# %% [markdown]
# Comparative chains (with entity identity)
#
# Entity = `(context, intervention, observed)`. Only `ComparativeOutcome`
# rows (`higher` / `lower` / `same`) are included; absolute rows are dropped.
# Context labels use cell type (`Cell line`) and culture notes from metadata,
# omitting a field when it is shared by every node in the peer set.
#
# Primary graph `U` is an undirected `MultiGraph`: one edge per unordered
# `{id, id}` relationship, with `relation="ordered"` or `"same"`. Ordered
# edges carry `lower_id` / `higher_id` (and entity ends). Digraph view `D`
# is derived from ordered edges only (lower → higher) for depth / ascent.
#
# Loads column layout from `case_study/breast_cancer/config.json` and rows
# from that config's `data` CSV. Console output and a largest-component plot
# are written under `analysis/scoring_data/logs/analyze_comparative_chains/`.

# %%
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from boolmore.io.load import load_json_config
from boolmore.io.nav import import_NAV_exps
from boolmore.io.paths import project_root
from boolmore.outcome import ComparativeOutcome
from boolmore.run_setup import _nav_column_kwargs


class Tee:
    """Write to stdout and a log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data: str) -> int:
        for stream in self.streams:
            stream.write(data)
            stream.flush()
        return len(data)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


# %%
REPO = project_root()
CONFIG_PATH = REPO / "case_study" / "breast_cancer" / "config.json"
LOG_DIR = Path(__file__).resolve().parent / "logs" / "analyze_comparative_chains"
LOG_DIR.mkdir(parents=True, exist_ok=True)
STAMP = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
LOG_PATH = LOG_DIR / f"analyze_comparative_chains_{STAMP}.log"
_log_file = open(LOG_PATH, "w", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, _log_file)

config = load_json_config(CONFIG_PATH)
DATA = (REPO / config["data"]).resolve()
nav_kwargs = _nav_column_kwargs(config)

print(f"config: {CONFIG_PATH}")
print(f"data:   {DATA}")
print(f"log:    {LOG_PATH}")

all_exps = import_NAV_exps(DATA, **nav_kwargs)
by_id = {e.id: e for e in all_exps}

CMP_RELATIONS = frozenset({"higher", "lower", "same"})


def is_comparative(exp) -> bool:
    return (
        isinstance(exp.outcome, ComparativeOutcome)
        and exp.outcome.relation in CMP_RELATIONS
    )


exps = [e for e in all_exps if is_comparative(e)]
n_hl = sum(1 for e in exps if e.outcome.relation in ("higher", "lower"))
n_same = sum(1 for e in exps if e.outcome.relation == "same")
n_abs = sum(1 for e in all_exps if not isinstance(e.outcome, ComparativeOutcome))
print(
    f"rows: {len(all_exps)}  |  comparative: {len(exps)}  "
    f"(higher/lower={n_hl}, same={n_same})  |  absolute (dropped): {n_abs}"
)

# %% [markdown]
# ## Build entity MultiGraph + ordered digraph view
#
# `U`: undirected multi-edges keyed by `{id,id}`. `D`: lower → higher view.

# %%
def entity_of(exp):
    return (exp.context, exp.intervention, exp.observed)


def fmt_asn(asn) -> str:
    return ",".join(f"{n}={v}" for n, v in asn) if asn else "-"


def meta_context_of(exp) -> tuple[str, str, str]:
    """Cell type / culture media fields from experiment metadata."""
    m = exp.metadata
    return (
        (m.get("Cell line") or "").strip() or "?",
        (m.get("Culture") or "").strip() or "?",
        (m.get("Culture notes") or "").strip(),
    )


def context_show_flags(metas: set[tuple[str, str, str]]) -> tuple[bool, bool]:
    """Show cell / notes only when that field is not uniform across ``metas``."""
    cells = {m[0] for m in metas}
    notes = {m[2] for m in metas}
    return len(cells) > 1, len(notes) > 1


def fmt_context_label(
    meta: tuple[str, str, str],
    *,
    show_cell: bool,
    show_notes: bool,
) -> str:
    """Relative context label, e.g. ``MCF7 full`` (no field prefixes)."""
    cell, _, notes = meta
    parts: list[str] = []
    if show_cell and cell:
        parts.append(cell)
    if show_notes and notes:
        parts.append(notes)
    return " ".join(parts)


def shared_context_title(metas: set[tuple[str, str, str]]) -> str:
    """Title fragment for fields shared by every meta (omit when mixed)."""
    cells = {m[0] for m in metas}
    notes = {m[2] for m in metas}
    parts: list[str] = []
    if len(cells) == 1 and next(iter(cells)):
        parts.append(next(iter(cells)))
    if len(notes) == 1 and next(iter(notes)):
        parts.append(next(iter(notes)))
    return " ".join(parts)


def label(
    ent,
    *,
    show_cell: bool = True,
    show_notes: bool = True,
) -> str:
    _, interv, obs = ent
    ctx = fmt_context_label(
        entity_to_meta[ent], show_cell=show_cell, show_notes=show_notes
    )
    interv_s = fmt_asn(interv)
    ids = sorted(entity_to_ids[ent])
    parts = [obs]
    if ctx:
        parts.append(ctx)
    parts.append(interv_s)
    parts.append(str(ids))
    return " ".join(parts)


def short_ent(ent) -> str:
    _, interv, obs = ent
    return f"{obs} {fmt_asn(interv)} {sorted(entity_to_ids[ent])}"


entity_to_ids: dict[tuple, set[int]] = defaultdict(set)
_entity_meta_vals: dict[tuple, set[tuple[str, str, str]]] = defaultdict(set)
for e in exps:
    ent = entity_of(e)
    entity_to_ids[ent].add(e.id)
    _entity_meta_vals[ent].add(meta_context_of(e))


def _collapse_metas(metas: set[tuple[str, str, str]]) -> tuple[str, str, str]:
    """Collapse possibly-conflicting metadata rows for one entity."""
    if len(metas) == 1:
        return next(iter(metas))
    cells = sorted({m[0] for m in metas})
    cultures = sorted({m[1] for m in metas})
    notes = sorted({m[2] for m in metas if m[2]})
    return (
        cells[0] if len(cells) == 1 else "|".join(cells),
        cultures[0] if len(cultures) == 1 else "|".join(cultures),
        "|".join(notes),
    )


entity_to_meta: dict[tuple, tuple[str, str, str]] = {
    ent: _collapse_metas(metas) for ent, metas in _entity_meta_vals.items()
}

U = nx.MultiGraph()
seen_id_pairs: set[frozenset[int]] = set()
self_pairs: set[frozenset[int]] = set()
skipped_other = 0
n_ordered_edges = 0
n_same_edges = 0

for e in exps:
    other = by_id.get(e.outcome.other_id)
    if other is None or not is_comparative(other):
        skipped_other += 1
        continue
    id_key = frozenset((e.id, other.id))
    if id_key in seen_id_pairs:
        # Reciprocal row of the same unordered relationship.
        continue
    seen_id_pairs.add(id_key)

    ea, eb = entity_of(e), entity_of(other)
    if ea == eb:
        self_pairs.add(id_key)
        continue

    edge_key = tuple(sorted(id_key))
    if e.outcome.relation == "same":
        U.add_edge(
            ea,
            eb,
            key=edge_key,
            relation="same",
            ids=edge_key,
        )
        n_same_edges += 1
    else:
        if e.outcome.relation == "lower":
            lower_ent, higher_ent = ea, eb
            lower_id, higher_id = e.id, other.id
        else:
            lower_ent, higher_ent = eb, ea
            lower_id, higher_id = other.id, e.id
        U.add_edge(
            ea,
            eb,
            key=edge_key,
            relation="ordered",
            lower_id=lower_id,
            higher_id=higher_id,
            lower_ent=lower_ent,
            higher_ent=higher_ent,
            ids=edge_key,
        )
        n_ordered_edges += 1


def ordered_view(U: nx.MultiGraph) -> nx.DiGraph:
    """Digraph view: ordered edges only, oriented lower → higher."""
    D = nx.DiGraph()
    for _, _, _, data in U.edges(keys=True, data=True):
        if data["relation"] != "ordered":
            continue
        src, dst = data["lower_ent"], data["higher_ent"]
        pair = (data["lower_id"], data["higher_id"])
        if D.has_edge(src, dst):
            D.edges[src, dst]["id_pairs"].add(pair)
        else:
            D.add_edge(src, dst, id_pairs={pair})
        D.add_node(src)
        D.add_node(dst)
    return D


D = ordered_view(U)
# Simple undirected projection for path-shape checks.
G = nx.Graph()
G.add_nodes_from(U.nodes())
G.add_edges_from((u, v) for u, v, _ in U.edges(keys=True))

n_multi = sum(1 for ids in entity_to_ids.values() if len(ids) > 1)
print(
    f"id pairs {len(seen_id_pairs)}  →  U multi-edges {U.number_of_edges()}  "
    f"(ordered={n_ordered_edges}, same={n_same_edges})  |  "
    f"simple edges {G.number_of_edges()}  |  D ordered edges {D.number_of_edges()}"
)
print(
    f"identity merges (≥2 ids): {n_multi}  |  self-comparisons: {len(self_pairs)}  |  "
    f"skipped (other not comparative): {skipped_other}"
)
if self_pairs:
    for pair in self_pairs:
        a, b = sorted(pair)
        print(f"  {a}↔{b}  {label(entity_of(by_id[a]))}")

# %%
def wcc_shared_fields(nodes) -> dict:
    contexts = {ent[0] for ent in nodes}
    metas = {entity_to_meta[ent] for ent in nodes}
    observeds = {ent[2] for ent in nodes}
    return {
        "n": len(nodes),
        "contexts": contexts,
        "metas": metas,
        "observeds": observeds,
        "shared_context": next(iter(contexts)) if len(contexts) == 1 else None,
        "shared_meta": next(iter(metas)) if len(metas) == 1 else None,
        "shared_observed": next(iter(observeds)) if len(observeds) == 1 else None,
    }


# %% [markdown]
# ## Multiple edges between the same entities
#
# Report every undirected entity pair with more than one multi-edge in `U`.

# %%
multi_entity_edges: dict[frozenset, list[dict]] = defaultdict(list)
for u, v, key, data in U.edges(keys=True, data=True):
    multi_entity_edges[frozenset((u, v))].append({"key": key, **data})

multi_entity_edges = {
    pair: edges for pair, edges in multi_entity_edges.items() if len(edges) > 1
}

print(f"entity pairs with multiple id-pair edges: {len(multi_entity_edges)}")
for pair in sorted(
    multi_entity_edges,
    key=lambda k: (-len(multi_entity_edges[k]), short_ent(next(iter(k)))),
):
    edges = multi_entity_edges[pair]
    metas = {entity_to_meta[ent] for ent in pair}
    show_cell, show_notes = context_show_flags(metas)
    shared_title = shared_context_title(metas)
    print(f"  {len(edges)} id-pairs  observed={sorted({e[2] for e in pair})}")
    if shared_title:
        print(f"    {shared_title}")
    if show_cell or show_notes:
        for ent in sorted(pair, key=short_ent):
            rel = fmt_context_label(
                entity_to_meta[ent], show_cell=show_cell, show_notes=show_notes
            )
            print(f"      {rel}  {short_ent(ent)}" if rel else f"      {short_ent(ent)}")
    ents = sorted(pair, key=short_ent)
    for data in sorted(edges, key=lambda d: (d["relation"], d["ids"])):
        if data["relation"] == "same":
            a, b = data["ids"]
            print(f"    same  {{{a},{b}}}  {short_ent(ents[0])}  ≈  {short_ent(ents[1])}")
        else:
            print(
                f"    ordered  ({data['lower_id']},{data['higher_id']})  "
                f"{short_ent(data['lower_ent'])}  →  {short_ent(data['higher_ent'])}"
            )

# %% [markdown]
# ## Connected-component context / observed consistency
#
# Expect each component of `U` to share one `observed` and one `context`.
# Report counter-examples.

# %%
cc_list = list(nx.connected_components(U))
mixed_obs = []
mixed_ctx = []
for i, nodes in enumerate(cc_list):
    info = wcc_shared_fields(nodes)
    if info["shared_observed"] is None:
        mixed_obs.append((i, info))
    if info["shared_context"] is None:
        mixed_ctx.append((i, info))

print(
    f"components: {len(cc_list)}  |  mixed observed: {len(mixed_obs)}  |  "
    f"mixed context: {len(mixed_ctx)}"
)
if mixed_obs:
    print("counter-example(s): component with multiple observed nodes")
    for i, info in mixed_obs:
        print(
            f"  cc#{i} size={info['n']}  observed={sorted(info['observeds'])}"
        )
else:
    print("all components share a single observed node")
if mixed_ctx:
    print("counter-example(s): component with multiple contexts")
    for i, info in mixed_ctx[:10]:
        show_cell, show_notes = context_show_flags(info["metas"])
        shared_title = shared_context_title(info["metas"])
        print(
            f"  cc#{i} size={info['n']}  "
            f"n_contexts={len(info['contexts'])}  "
            f"observed={sorted(info['observeds'])}"
        )
        if shared_title:
            print(f"    {shared_title}")
        delta_to_ents: dict[str, list] = defaultdict(list)
        for ent in cc_list[i]:
            rel = fmt_context_label(
                entity_to_meta[ent], show_cell=show_cell, show_notes=show_notes
            )
            delta_to_ents[rel or "-"].append(ent)
        for delta in sorted(delta_to_ents):
            ents = delta_to_ents[delta]
            ids = sorted({rid for e in ents for rid in entity_to_ids[e]})
            print(f"    {delta}")
            print(f"      {ids}")
            print(f"      {[fmt_asn(e[1]) for e in ents[:5]]}")
    if len(mixed_ctx) > 10:
        print(f"  … and {len(mixed_ctx) - 10} more")
else:
    print("all components share a single context")

# %% [markdown]
# ## Plot largest connected component
#
# Shared observed (and context, when uniform) go in the title. Ordered edges
# use the digraph view (arrows); same edges are undirected.

# %%
def node_plot_label(
    ent,
    *,
    show_cell: bool,
    show_notes: bool,
    show_observed: bool,
) -> str:
    _, interv, obs = ent
    ids = sorted(entity_to_ids[ent])
    lines = []
    if show_observed:
        lines.append(obs)
    ctx = fmt_context_label(
        entity_to_meta[ent], show_cell=show_cell, show_notes=show_notes
    )
    if ctx:
        lines.append(ctx)
    lines.append(fmt_asn(interv))
    lines.append(str(ids))
    return "\n".join(lines)


def plot_largest_component(U: nx.MultiGraph, D: nx.DiGraph, path: Path) -> tuple[int, int]:
    cc = max(nx.connected_components(U), key=len)
    HU = U.subgraph(cc).copy()
    HD = D.subgraph(cc).copy()
    shared = wcc_shared_fields(HU.nodes())
    show_observed = shared["shared_observed"] is None
    show_cell, show_notes = context_show_flags(shared["metas"])
    shared_title = shared_context_title(shared["metas"])

    # Layer by ordered digraph view when it is a DAG; else spring on U.
    if HD.number_of_edges() and nx.is_directed_acyclic_graph(HD):
        layer: dict = {}
        # Nodes with no ordered incident edges stay at layer 0.
        for node in HU.nodes():
            if node not in HD:
                layer[node] = 0
        for node in nx.topological_sort(HD):
            preds = list(HD.predecessors(node))
            layer[node] = 0 if not preds else 1 + max(layer[p] for p in preds)
        for node, L in layer.items():
            HU.nodes[node]["layer"] = L
        # multipartite needs every node tagged.
        for node in HU.nodes():
            HU.nodes[node].setdefault("layer", 0)
        pos = nx.multipartite_layout(HU, subset_key="layer", align="horizontal")
    else:
        pos = nx.spring_layout(HU, seed=0, k=2.2 / max(HU.number_of_nodes(), 1) ** 0.5)

    if HU.number_of_nodes():
        xs = [p[0] for p in pos.values()]
        span = max(xs) - min(xs) if max(xs) != min(xs) else 1.0
        pos = {n: (x * 1.8 / span, y) for n, (x, y) in pos.items()}

    n_ord = sum(
        1 for _, _, _, d in HU.edges(keys=True, data=True) if d["relation"] == "ordered"
    )
    n_same_e = sum(
        1 for _, _, _, d in HU.edges(keys=True, data=True) if d["relation"] == "same"
    )
    title_lines = [
        f"Largest comparative component  ({HU.number_of_nodes()} entities, "
        f"{HU.number_of_edges()} edges: ordered={n_ord}, same={n_same_e})",
    ]
    if shared["shared_observed"] is not None:
        title_lines.append(f"observed = {shared['shared_observed']}")
    else:
        title_lines.append(f"observed = mixed {sorted(shared['observeds'])}")
    if shared_title:
        title_lines.append(shared_title)
    elif show_cell or show_notes:
        title_lines.append(
            f"mixed context ({len(shared['contexts'])} distinct)"
        )

    fig, ax = plt.subplots(figsize=(24, 14))
    nx.draw_networkx_nodes(
        HU, pos, ax=ax, node_size=700, node_color="#d9e8f5", edgecolors="#335"
    )

    ordered_arcs = [
        (d["lower_ent"], d["higher_ent"])
        for _, _, _, d in HU.edges(keys=True, data=True)
        if d["relation"] == "ordered"
    ]
    # Collapse parallel ordered arcs for drawing; labels list all id pairs.
    ordered_unique = list({(a, b) for a, b in ordered_arcs})
    same_edges = [
        (u, v)
        for u, v, _, d in HU.edges(keys=True, data=True)
        if d["relation"] == "same"
    ]
    same_unique = list({frozenset((u, v)): (u, v) for u, v in same_edges}.values())

    if ordered_unique:
        nx.draw_networkx_edges(
            HD,
            pos,
            edgelist=ordered_unique,
            ax=ax,
            arrows=True,
            arrowstyle="-|>",
            arrowsize=14,
            edge_color="#555",
            width=1.2,
            connectionstyle="arc3,rad=0.05",
            min_source_margin=18,
            min_target_margin=18,
        )
    if same_unique:
        nx.draw_networkx_edges(
            HU,
            pos,
            edgelist=same_unique,
            ax=ax,
            arrows=False,
            edge_color="#2a6f97",
            width=1.6,
            style="dashed",
        )

    nx.draw_networkx_labels(
        HU,
        pos,
        labels={
            n: node_plot_label(
                n,
                show_cell=show_cell,
                show_notes=show_notes,
                show_observed=show_observed,
            )
            for n in HU.nodes()
        },
        ax=ax,
        font_size=6.5,
        font_family="monospace",
        verticalalignment="center",
        bbox={
            "boxstyle": "round,pad=0.15",
            "facecolor": "white",
            "edgecolor": "#8899aa",
            "alpha": 0.92,
            "linewidth": 0.6,
        },
    )

    edge_labels: dict[tuple, str] = {}
    for u, v in ordered_unique:
        pairs = sorted(HD.edges[u, v]["id_pairs"]) if HD.has_edge(u, v) else []
        edge_labels[(u, v)] = "\n".join(f"({a},{b})" for a, b in pairs)
    for u, v in same_unique:
        ids_list = []
        for d in HU.get_edge_data(u, v).values():
            if d["relation"] == "same":
                a, b = d["ids"]
                ids_list.append(f"{{{a},{b}}}")
        edge_labels[(u, v)] = "\n".join(ids_list)
    if edge_labels:
        nx.draw_networkx_edge_labels(
            HU,
            pos,
            edge_labels=edge_labels,
            ax=ax,
            font_size=5,
            font_color="#8b1a1a",
            rotate=False,
            label_pos=0.4,
        )

    ax.set_title("\n".join(title_lines), fontsize=11, loc="left")
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return HU.number_of_nodes(), HU.number_of_edges()


WCC_PATH = LOG_DIR / f"largest_wcc_{STAMP}.png"
n_nodes, n_edges = plot_largest_component(U, D, WCC_PATH)
print(f"largest component: {n_nodes} nodes, {n_edges} edges  →  {WCC_PATH}")

# %% [markdown]
# ## Classify connected groups
#
# Path = undirected simple degrees `[1,1,2,…,2]`. Depth = `#entities` on
# `nx.dag_longest_path` in ordered view `D`.

# %%
def is_path(H: nx.Graph) -> bool:
    n = H.number_of_nodes()
    if n <= 1:
        return True
    return sorted(d for _, d in H.degree()) == [1, 1] + [2] * (n - 2)


rows = []
for cc in nx.connected_components(U):
    H = G.subgraph(cc)
    HD = D.subgraph(cc)
    ascent = (
        nx.dag_longest_path(HD)
        if HD.number_of_nodes() and nx.is_directed_acyclic_graph(HD)
        else []
    )
    n_same_cc = sum(
        1
        for u, v, _, d in U.subgraph(cc).edges(keys=True, data=True)
        if d["relation"] == "same"
    )
    rows.append(
        {
            "size": len(cc),
            "depth": len(ascent) or None,
            "path": is_path(H),
            "observed": sorted({e[2] for e in cc}),
            "ascent": ascent,
            "H": H,
            "n_same_edges": n_same_cc,
        }
    )

groups = pd.DataFrame(rows).sort_values(
    ["depth", "size"], ascending=[True, False], ignore_index=True
)

print(f"groups: {len(groups)}")
print("size counts:", dict(sorted(Counter(groups["size"]).items())))
print(
    f"path: {(groups['path']).sum()}  "
    f"(≥3 entities: {((groups['path']) & (groups['size'] >= 3)).sum()})  |  "
    f"non-linear: {(~groups['path']).sum()}  |  "
    f"with same-edges: {(groups['n_same_edges'] > 0).sum()}"
)

# %% [markdown]
# ## By depth

# %%
depth_summary = (
    groups.groupby("depth", dropna=False)
    .agg(n_groups=("size", "size"), size_min=("size", "min"), size_max=("size", "max"))
    .reset_index()
)
depth_summary["sizes"] = depth_summary["depth"].map(
    lambda d: dict(sorted(Counter(groups.loc[groups["depth"] == d, "size"]).items()))
)
print(depth_summary.to_string(index=False))

# %% [markdown]
# ## Max depth by observed node
#
# For each observed node, max ordered-path depth over components that
# contain it (`None` if that component has no ordered ascent).

# %%
obs_depth = (
    groups.explode("observed")
    .groupby("observed", dropna=False)
    .agg(
        max_depth=("depth", "max"),
        n_components=("size", "size"),
        max_component_size=("size", "max"),
    )
    .reset_index()
    .sort_values(["max_depth", "observed"], ascending=[False, True], ignore_index=True)
)
print("max depth by observed node:")
print(obs_depth.to_string(index=False))

# %% [markdown]
# ## Notable groups
#
# Non-linear groups and any group with depth ≥ 3 (show longest ascent).

# %%
notable = groups[(~groups["path"]) | (groups["depth"] >= 3)]
for _, s in notable.iterrows():
    shape = "path" if s["path"] else "branch"
    same_note = f"  same_edges={s['n_same_edges']}" if s["n_same_edges"] else ""
    metas = {entity_to_meta[ent] for ent in s["H"].nodes()}
    show_cell, show_notes = context_show_flags(metas)
    shared_title = shared_context_title(metas)
    shared_bit = f"  {shared_title}" if shared_title else ""
    print(
        f"depth={s['depth']}  size={s['size']}  {shape}  "
        f"{s['observed']}{shared_bit}{same_note}"
    )
    if s["depth"] and s["depth"] >= 3:
        for ent in s["ascent"]:
            print(f"  {label(ent, show_cell=show_cell, show_notes=show_notes)}")
    elif not s["path"]:
        hubs = sorted(
            ((d, ent) for ent, d in s["H"].degree() if d >= 3), reverse=True
        )
        for d, ent in hubs[:3]:
            print(
                f"  hub deg={d}: "
                f"{label(ent, show_cell=show_cell, show_notes=show_notes)}"
            )
