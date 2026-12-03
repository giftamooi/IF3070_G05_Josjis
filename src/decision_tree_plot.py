import heapq
import itertools
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# akses atribut-atribut dari model
def first(obj, names):
    for n in names:
        if hasattr(obj, n):
            return getattr(obj, n)
    raise AttributeError(f"{type(obj).__name__} tidak punya salah satu dari {names}")

def info(model):
    return {
        "root": first(model, ["root", "root_"]),
        "classes": first(model, ["classes", "classes_"]),
        "names": first(model, ["feature_names", "feature_names_"]),
        "categorymap": first(model, ["categorical_mapping", "categorical_maps_"]),
    }

def counts(node):
    return np.asarray(first(node, ["counts", "counts_"]))

def condition(split, tree_info):
    name = tree_info["names"][split.feature]
    if split.is_categorical:
        inv = {code: v for v, code in tree_info["categorymap"][split.feature].items()}
        return f"{name} == {inv.get(int(split.value), split.value)}"
    return f"{name} <= {split.value:.3g}"

def count_leaves(node):
    if node.is_leaf:
        return 1
    return count_leaves(node.left) + count_leaves(node.right)

# piliih top n node internal yang ditampilkan.
def select_internal(root, top_n):
    if top_n is None:
        return None
    shown = set()
    if root.is_leaf or top_n <= 0:
        return shown
    tie = itertools.count()
    heap = [(-root.split.gain, next(tie), root)]
    while heap and len(shown) < top_n:
        _, _, node = heapq.heappop(heap)
        shown.add(id(node))
        for child in (node.left, node.right):
            if not child.is_leaf:
                heapq.heappush(heap, (-child.split.gain, next(tie), child))
    return shown

def build_view(node, shown):
    if node.is_leaf:
        return {"node": node, "kind": "leaf", "children": []}
    if shown is not None and id(node) not in shown:
        return {"node": node, "kind": "cut", "children": []}
    return {
        "node": node,
        "kind": "split",
        "children": [build_view(node.left, shown), build_view(node.right, shown)],
    }

# isi urutan daun dan depth
def layout(view, depth, counter):
    view["y"] = -float(depth)
    if not view["children"]:
        view["x"] = float(next(counter))
        return depth
    depths = [layout(c, depth + 1, counter) for c in view["children"]]
    view["x"] = float(np.mean([c["x"] for c in view["children"]]))
    return max(depths)

def label(view, tree_info):
    node = view["node"]
    c = counts(node)
    n = int(c.sum())
    cls = tree_info["classes"][int(np.argmax(c))]
    cnt = "[" + ", ".join(str(int(x)) for x in c) + "]"
    if view["kind"] == "split":
        s = node.split
        arah = "kiri" if s.nan_left else "kanan"
        return f"{condition(s, tree_info)}\ngain={s.gain:.3f}  n={n}\ncounts={cnt}\nNaN\u2192{arah}"
    if view["kind"] == "cut":
        return f"(dipotong)\nn={n}  kelas {cls}\ncounts={cnt}"
    return f"kelas {cls}\nn={n}\ncounts={cnt}"

def plot_tree_scratch(model, top_n=None, path=None, figsize=None, dpi=150, fontsize=8, max_leaves=60):
    tree_info = info(model)
    root = tree_info["root"]
    if top_n is None and count_leaves(root) > max_leaves:
        raise ValueError(
            f"Pohon punya {count_leaves(root)} daun (> {max_leaves}). Set top_n agar visualisasi terbaca."
        )
    shown = select_internal(root, top_n)
    view = build_view(root, shown)
    counter = itertools.count()
    max_depth = layout(view, 0, counter)
    n_slots = next(counter)
    if figsize is None:
        figsize = (max(7.0, 2.6 * n_slots), max(4.0, 1.9 * (max_depth + 1)))
    fig, ax = plt.subplots(figsize=figsize)
    cmap = plt.get_cmap("Pastel1")

    def draw(v, parent=None, edge_label=None):
        if parent is not None:
            ax.plot([parent["x"], v["x"]], [parent["y"] - 0.14, v["y"] + 0.14],
                    color="gray", lw=1, zorder=1)
            ax.text((parent["x"] + v["x"]) / 2, (parent["y"] + v["y"]) / 2, edge_label,
                    fontsize=fontsize, ha="center", va="center", color="dimgray",
                    bbox=dict(fc="white", ec="none", pad=0.5), zorder=2)
        if v["kind"] == "cut":
            color = "lightgray"
        else:
            color = cmap(int(np.argmax(counts(v["node"]))) % 9)
        ax.text(v["x"], v["y"], label(v, tree_info), ha="center", va="center",
                fontsize=fontsize, zorder=3,
                bbox=dict(boxstyle="round,pad=0.35", fc=color, ec="dimgray"))
        for child, lab in zip(v["children"], ("ya", "tidak")):
            draw(child, v, lab)

    draw(view)
    handles = [Patch(fc=cmap(i % 9), ec="dimgray", label=f"kelas {c}")
               for i, c in enumerate(tree_info["classes"])]
    handles.append(Patch(fc="lightgray", ec="dimgray", label="dipotong (top_n)"))
    ax.legend(handles=handles, loc="upper right", fontsize=fontsize + 1)
    ax.set_xlim(-0.7, n_slots - 0.3)
    ax.set_ylim(-max_depth - 0.7, 0.7)
    ax.axis("off")
    ax.set_title("Decision tree" + (f" (top_n={top_n})" if top_n is not None else ""))
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return fig