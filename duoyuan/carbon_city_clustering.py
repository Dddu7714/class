# -*- coding: utf-8 -*-
"""
省域/城市碳排放数据聚类分析脚本

功能：
1. 读取 carbon.xlsx 中的省份/城市面板数据；
2. 可选择按“最新年份”“指定年份”或“多年均值”构造每个地区一条样本；
3. 对数值指标标准化后进行 K-Means 聚类；
4. 自动评估 K 值（肘部法 + 轮廓系数），也可手动指定 K；
5. 保存聚类结果、聚类均值、标准化聚类中心、K 值评价指标和图形。

运行示例：
    python carbon_city_clustering.py
    python carbon_city_clustering.py --input carbon.xlsx --output clustering_results --year latest --k auto
    python carbon_city_clustering.py --year 2021 --k 3
    python carbon_city_clustering.py --year mean --k 4

依赖：
    pip install pandas numpy matplotlib scikit-learn openpyxl scipy
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")


# =============================
# 0. 默认参数
# =============================

DEFAULT_INPUT = "carbon.xlsx"
DEFAULT_OUTPUT = "carbon_cluster_outputs"

# 默认用于聚类的指标。若你的数据列名不同，可在命令行中用 --features 自定义。
DEFAULT_FEATURES = [
    "人均GDP",
    "人口",
    "城镇化率",
    "能源消费",
    "煤炭占比",
    "第二产业",
    "人均消费支出",
    "森林覆盖率",
    "总GDP",
    "碳排放强度",
    "碳排放量",
]

# 也可以使用全部连续指标，包含其他能源占比、第一产业、第三产业等。
ALL_NUMERIC_FEATURES = [
    "人均GDP",
    "人口",
    "城镇化率",
    "能源消费",
    "煤炭占比",
    "其他能源占比",
    "第一产业",
    "第二产业",
    "第三产业",
    "人均消费支出",
    "森林覆盖率",
    "总GDP",
    "碳排放强度",
    "碳排放量",
]


# =============================
# 1. 字体和绘图设置
# =============================

def setup_matplotlib() -> None:
    """尽量设置中文字体，避免中文乱码。"""
    plt.rcParams["axes.unicode_minus"] = False
    candidate_fonts = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "Arial Unicode MS",
        "PingFang SC",
        "WenQuanYi Micro Hei",
        "DejaVu Sans",
    ]
    plt.rcParams["font.sans-serif"] = candidate_fonts


# =============================
# 2. 数据读取和整理
# =============================

def clean_region_name(x: object) -> str:
    """清理省份/城市名称中的空格，例如 '河  北' -> '河北'。"""
    if pd.isna(x):
        return ""
    return str(x).replace(" ", "").replace("\u3000", "").strip()


def read_data(input_path: str | Path, sheet_name: str | int | None = 0) -> pd.DataFrame:
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"没有找到输入文件：{input_path.resolve()}")

    df = pd.read_excel(input_path, sheet_name=sheet_name)
    df.columns = [str(c).strip() for c in df.columns]

    required_cols = {"年份", "省份"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"数据中缺少必要列：{missing}。当前列名为：{list(df.columns)}")

    df["省份"] = df["省份"].apply(clean_region_name)
    df["年份"] = pd.to_numeric(df["年份"], errors="coerce")

    # 尝试将除省份外的其他列转为数值
    for col in df.columns:
        if col != "省份":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["年份", "省份"])
    return df


def parse_features(df: pd.DataFrame, features_arg: str) -> List[str]:
    """根据命令行参数确定聚类变量。"""
    if features_arg.lower() == "default":
        features = [c for c in DEFAULT_FEATURES if c in df.columns]
    elif features_arg.lower() == "all":
        features = [c for c in ALL_NUMERIC_FEATURES if c in df.columns]
    else:
        features = [c.strip() for c in features_arg.split(",") if c.strip()]

    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"以下聚类变量在数据中不存在：{missing}")

    if len(features) < 2:
        raise ValueError("用于聚类的变量至少需要 2 个。")

    return features


def build_region_level_data(df: pd.DataFrame, features: List[str], year: str) -> pd.DataFrame:
    """
    将面板数据整理成每个地区一行。

    year 参数：
    - 'latest'：每个地区取最新年份记录；
    - 'mean'：每个地区取所有年份均值；
    - 具体年份，如 '2021'：只取该年份。
    """
    year = str(year).strip().lower()

    if year == "latest":
        temp = df.sort_values(["省份", "年份"]).groupby("省份", as_index=False).tail(1)
        temp = temp[["省份", "年份"] + features].copy()
        temp = temp.rename(columns={"年份": "数据年份"})
    elif year == "mean":
        agg_dict = {col: "mean" for col in features}
        temp = df.groupby("省份", as_index=False).agg(agg_dict)
        year_range = df.groupby("省份")["年份"].agg(["min", "max"]).reset_index()
        year_range["数据年份"] = year_range["min"].astype(int).astype(str) + "-" + year_range["max"].astype(int).astype(str)
        temp = temp.merge(year_range[["省份", "数据年份"]], on="省份", how="left")
        temp = temp[["省份", "数据年份"] + features]
    else:
        try:
            year_int = int(float(year))
        except ValueError as exc:
            raise ValueError("--year 只能是 latest、mean 或具体年份，例如 2021。") from exc
        temp = df.loc[df["年份"] == year_int, ["省份", "年份"] + features].copy()
        if temp.empty:
            available_years = sorted(df["年份"].dropna().astype(int).unique().tolist())
            raise ValueError(f"数据中没有年份 {year_int}。可用年份包括：{available_years}")
        temp = temp.rename(columns={"年份": "数据年份"})

    # 删除聚类变量存在缺失的地区
    before = temp.shape[0]
    temp = temp.dropna(subset=features).reset_index(drop=True)
    after = temp.shape[0]
    if after < before:
        print(f"提示：因聚类变量缺失，删除 {before - after} 个地区样本。")

    if temp.shape[0] < 3:
        raise ValueError("可用于聚类的地区样本太少，至少需要 3 个。")

    return temp


# =============================
# 3. 聚类建模
# =============================

def evaluate_k_values(X_scaled: np.ndarray, max_k: int, random_state: int) -> pd.DataFrame:
    """计算不同 K 值下的 SSE 和轮廓系数。"""
    n = X_scaled.shape[0]
    max_k = min(max_k, n - 1)
    rows = []
    for k in range(2, max_k + 1):
        model = KMeans(n_clusters=k, random_state=random_state, n_init=10, algorithm="lloyd")
        labels = model.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels) if len(set(labels)) > 1 else np.nan
        rows.append({"K": k, "SSE_Inertia": model.inertia_, "Silhouette": sil})
    return pd.DataFrame(rows)


def choose_k(k_arg: str, metrics_df: pd.DataFrame) -> int:
    """自动或手动选择 K。"""
    k_arg = str(k_arg).strip().lower()
    if k_arg == "auto":
        best_row = metrics_df.loc[metrics_df["Silhouette"].idxmax()]
        return int(best_row["K"])
    try:
        k = int(k_arg)
    except ValueError as exc:
        raise ValueError("--k 只能是 auto 或整数，例如 3。") from exc

    if k < 2:
        raise ValueError("K 至少为 2。")
    if k not in metrics_df["K"].tolist():
        raise ValueError(f"K={k} 超出可评估范围。当前可用范围为 {metrics_df['K'].min()} 到 {metrics_df['K'].max()}。")
    return k


def relabel_clusters_by_carbon(result_df: pd.DataFrame, features: List[str]) -> Tuple[pd.DataFrame, dict]:
    """
    为了让类别更容易解释，按每类的平均碳排放量从低到高重新编号。
    如果没有“碳排放量”，则按所有聚类变量均值的综合得分排序。
    """
    if "碳排放量" in result_df.columns:
        order = result_df.groupby("Cluster_raw")["碳排放量"].mean().sort_values().index.tolist()
    else:
        temp = result_df.groupby("Cluster_raw")[features].mean()
        score = temp.mean(axis=1)
        order = score.sort_values().index.tolist()

    mapping = {old: new + 1 for new, old in enumerate(order)}
    result_df["聚类类别"] = result_df["Cluster_raw"].map(mapping)

    k = len(order)
    if k == 3:
        name_map = {
            1: "第1类：低碳排放水平地区",
            2: "第2类：中等碳排放水平地区",
            3: "第3类：高碳排放水平地区",
        }
    else:
        name_map = {i: f"第{i}类地区" for i in range(1, k + 1)}
    result_df["类别解释"] = result_df["聚类类别"].map(name_map)
    result_df = result_df.drop(columns=["Cluster_raw"])
    return result_df, name_map


def run_clustering(region_df: pd.DataFrame, features: List[str], k_arg: str, max_k: int, random_state: int):
    X = region_df[features].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    metrics_df = evaluate_k_values(X_scaled, max_k=max_k, random_state=random_state)
    selected_k = choose_k(k_arg, metrics_df)

    kmeans = KMeans(n_clusters=selected_k, random_state=random_state, n_init=10, algorithm="lloyd")
    raw_labels = kmeans.fit_predict(X_scaled)

    # PCA 仅用于二维可视化
    pca = PCA(n_components=2, random_state=random_state)
    pca_score = pca.fit_transform(X_scaled)

    result_df = region_df.copy()
    result_df["Cluster_raw"] = raw_labels
    result_df["PC1"] = pca_score[:, 0]
    result_df["PC2"] = pca_score[:, 1]
    result_df, cluster_name_map = relabel_clusters_by_carbon(result_df, features)

    # 对重编号后的聚类中心进行重新计算，更容易解释
    cluster_summary = result_df.groupby(["聚类类别", "类别解释"])[features].agg(["count", "mean", "std"]).round(4)
    cluster_mean = result_df.groupby(["聚类类别", "类别解释"])[features].mean().round(4)
    cluster_count = result_df.groupby(["聚类类别", "类别解释"]).size().reset_index(name="地区数量")

    # 标准化中心：按重编号类别计算均值
    scaled_df = pd.DataFrame(X_scaled, columns=features)
    scaled_df["聚类类别"] = result_df["聚类类别"].values
    scaled_centers = scaled_df.groupby("聚类类别")[features].mean().round(4)

    pca_info = pd.DataFrame({
        "指标": ["PC1解释方差比例", "PC2解释方差比例", "PC1+PC2累计解释比例"],
        "数值": [pca.explained_variance_ratio_[0], pca.explained_variance_ratio_[1], pca.explained_variance_ratio_.sum()],
    })

    return {
        "X_scaled": X_scaled,
        "scaler": scaler,
        "kmeans": kmeans,
        "metrics_df": metrics_df,
        "selected_k": selected_k,
        "result_df": result_df,
        "cluster_summary": cluster_summary,
        "cluster_mean": cluster_mean,
        "cluster_count": cluster_count,
        "scaled_centers": scaled_centers,
        "pca_info": pca_info,
        "features": features,
        "cluster_name_map": cluster_name_map,
    }


# =============================
# 4. 结果保存和绘图
# =============================

def save_tables(outputs: dict, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    result_df = outputs["result_df"]
    metrics_df = outputs["metrics_df"]
    cluster_mean = outputs["cluster_mean"]
    cluster_count = outputs["cluster_count"]
    scaled_centers = outputs["scaled_centers"]
    pca_info = outputs["pca_info"]
    selected_k = outputs["selected_k"]
    features = outputs["features"]

    result_df.to_csv(output_dir / "cluster_result.csv", index=False, encoding="utf-8-sig")
    cluster_mean.to_csv(output_dir / "cluster_mean_by_class.csv", encoding="utf-8-sig")
    metrics_df.to_csv(output_dir / "k_value_evaluation.csv", index=False, encoding="utf-8-sig")

    # Excel 汇总文件
    excel_path = output_dir / "carbon_city_cluster_results.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        result_df.to_excel(writer, sheet_name="聚类结果", index=False)
        cluster_count.to_excel(writer, sheet_name="各类地区数量", index=False)
        cluster_mean.to_excel(writer, sheet_name="各类指标均值")
        scaled_centers.to_excel(writer, sheet_name="标准化聚类中心")
        metrics_df.to_excel(writer, sheet_name="K值评价", index=False)
        pca_info.to_excel(writer, sheet_name="PCA解释率", index=False)

    # 每类地区名单 TXT
    txt_path = output_dir / "cluster_members.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("省域/城市碳排放聚类分析结果\n")
        f.write(f"最终聚类数 K = {selected_k}\n")
        f.write(f"聚类变量：{', '.join(features)}\n\n")
        for cls, g in result_df.sort_values(["聚类类别", "省份"]).groupby("聚类类别"):
            label = g["类别解释"].iloc[0]
            members = "、".join(g["省份"].tolist())
            f.write(f"{label}（{len(g)}个）：{members}\n")


def plot_k_evaluation(metrics_df: pd.DataFrame, selected_k: int, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)

    # 肘部法图
    plt.figure(figsize=(7.5, 5))
    plt.plot(metrics_df["K"], metrics_df["SSE_Inertia"], marker="o", linewidth=2)
    plt.axvline(selected_k, linestyle="--", linewidth=1.5)
    plt.xlabel("聚类数 K")
    plt.ylabel("组内平方和 SSE")
    plt.title("K-Means 聚类肘部法图")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "fig_01_elbow_method.png", dpi=300)
    plt.close()

    # 轮廓系数图
    plt.figure(figsize=(7.5, 5))
    plt.plot(metrics_df["K"], metrics_df["Silhouette"], marker="o", linewidth=2)
    plt.axvline(selected_k, linestyle="--", linewidth=1.5)
    plt.xlabel("聚类数 K")
    plt.ylabel("轮廓系数")
    plt.title("不同 K 值下的轮廓系数")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "fig_02_silhouette_score.png", dpi=300)
    plt.close()


def plot_pca_scatter(result_df: pd.DataFrame, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    plt.figure(figsize=(8, 6))
    classes = sorted(result_df["聚类类别"].unique())
    markers = ["o", "s", "^", "D", "P", "X", "v", "<", ">"]

    for idx, cls in enumerate(classes):
        g = result_df[result_df["聚类类别"] == cls]
        label = g["类别解释"].iloc[0]
        plt.scatter(g["PC1"], g["PC2"], s=65, alpha=0.82, marker=markers[idx % len(markers)], label=label)
        for _, row in g.iterrows():
            plt.text(row["PC1"], row["PC2"], row["省份"], fontsize=8, alpha=0.8)

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("地区聚类结果的 PCA 二维展示")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(output_dir / "fig_03_pca_cluster_scatter.png", dpi=300)
    plt.close()


def plot_cluster_heatmap(cluster_mean: pd.DataFrame, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    # 对聚类均值按列标准化，便于比较每类相对高低
    temp = cluster_mean.copy()
    temp_z = (temp - temp.mean(axis=0)) / temp.std(axis=0, ddof=0)
    temp_z = temp_z.fillna(0)

    fig, ax = plt.subplots(figsize=(max(9, temp_z.shape[1] * 0.85), max(4.8, temp_z.shape[0] * 1.2)))
    im = ax.imshow(temp_z.values, aspect="auto")
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("相对水平（标准化后）")

    ax.set_xticks(np.arange(temp_z.shape[1]))
    ax.set_yticks(np.arange(temp_z.shape[0]))
    ax.set_xticklabels(temp_z.columns, rotation=45, ha="right")
    ax.set_yticklabels([str(i[1]) if isinstance(i, tuple) else str(i) for i in temp_z.index])

    for i in range(temp_z.shape[0]):
        for j in range(temp_z.shape[1]):
            ax.text(j, i, f"{temp_z.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)

    ax.set_title("各聚类类别指标均值相对水平热力图")
    plt.tight_layout()
    plt.savefig(output_dir / "fig_04_cluster_feature_heatmap.png", dpi=300)
    plt.close()


def plot_dendrogram_if_available(X_scaled: np.ndarray, result_df: pd.DataFrame, output_dir: str | Path) -> None:
    """可选：绘制层次聚类树状图。若 scipy 不可用，则跳过。"""
    try:
        from scipy.cluster.hierarchy import linkage, dendrogram
    except Exception:
        return

    output_dir = Path(output_dir)
    Z = linkage(X_scaled, method="ward")
    plt.figure(figsize=(10, 6))
    dendrogram(Z, labels=result_df["省份"].tolist(), leaf_rotation=45, leaf_font_size=9)
    plt.title("层次聚类树状图（Ward 方法）")
    plt.ylabel("距离")
    plt.tight_layout()
    plt.savefig(output_dir / "fig_05_hierarchical_dendrogram.png", dpi=300)
    plt.close()


def save_figures(outputs: dict, output_dir: str | Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_k_evaluation(outputs["metrics_df"], outputs["selected_k"], output_dir)
    plot_pca_scatter(outputs["result_df"], output_dir)
    plot_cluster_heatmap(outputs["cluster_mean"], output_dir)
    plot_dendrogram_if_available(outputs["X_scaled"], outputs["result_df"], output_dir)


def save_markdown_summary(outputs: dict, output_dir: str | Path, year: str) -> None:
    output_dir = Path(output_dir)
    result_df = outputs["result_df"]
    metrics_df = outputs["metrics_df"]
    selected_k = outputs["selected_k"]
    features = outputs["features"]

    row = metrics_df[metrics_df["K"] == selected_k].iloc[0]
    md = []
    md.append("# 省域/城市碳排放聚类分析结果说明\n")
    md.append(f"- 数据构造方式：{year}\n")
    md.append(f"- 聚类变量：{', '.join(features)}\n")
    md.append(f"- 最终选择的聚类数：K = {selected_k}\n")
    md.append(f"- 对应 SSE：{row['SSE_Inertia']:.4f}\n")
    md.append(f"- 对应轮廓系数：{row['Silhouette']:.4f}\n\n")

    md.append("## 各类别地区名单\n")
    for cls, g in result_df.sort_values(["聚类类别", "省份"]).groupby("聚类类别"):
        label = g["类别解释"].iloc[0]
        members = "、".join(g["省份"].tolist())
        md.append(f"- {label}（{len(g)}个）：{members}\n")

    md.append("\n## 报告写作提示\n")
    md.append("1. 可结合 `cluster_mean_by_class.csv` 解释每类地区在能源消费、总GDP、碳排放强度和碳排放量上的差异。\n")
    md.append("2. 若 K=3，可将三类解释为低碳排放水平、中等碳排放水平和高碳排放水平地区。\n")
    md.append("3. `fig_03_pca_cluster_scatter.png` 可放入正文，用于展示聚类结果在二维主成分空间中的分布。\n")
    md.append("4. `fig_04_cluster_feature_heatmap.png` 可用于解释各类地区的指标特征。\n")

    with open(output_dir / "cluster_analysis_summary.md", "w", encoding="utf-8") as f:
        f.write("".join(md))


# =============================
# 5. 主函数
# =============================

def main() -> None:
    parser = argparse.ArgumentParser(description="省域/城市碳排放数据聚类分析")
    parser.add_argument("--input", type=str, default=DEFAULT_INPUT, help="输入 Excel 文件路径，默认 carbon.xlsx")
    parser.add_argument("--sheet", type=str, default="0", help="工作表名称或序号，默认第一个工作表")
    parser.add_argument("--output", type=str, default=DEFAULT_OUTPUT, help="输出文件夹，默认 carbon_cluster_outputs")
    parser.add_argument("--year", type=str, default="latest", help="latest=取各地区最新年份；mean=多年均值；或指定年份，如 2021")
    parser.add_argument("--k", type=str, default="auto", help="auto=按轮廓系数自动选择；或指定整数，如 3")
    parser.add_argument("--max-k", type=int, default=8, help="自动评估时最大 K 值，默认 8")
    parser.add_argument("--features", type=str, default="default", help="default=默认指标；all=全部数值指标；或用逗号自定义变量名")
    parser.add_argument("--random-state", type=int, default=2026, help="随机种子，保证结果可复现")
    args = parser.parse_args()

    setup_matplotlib()

    # sheet 参数处理：可传 sheet 名，也可传 0、1 这样的序号
    sheet: str | int
    if str(args.sheet).isdigit():
        sheet = int(args.sheet)
    else:
        sheet = args.sheet

    print("正在读取数据……")
    df = read_data(args.input, sheet_name=sheet)
    features = parse_features(df, args.features)
    print(f"原始数据维度：{df.shape}")
    print(f"聚类变量：{features}")

    print("正在构造地区层面数据……")
    region_df = build_region_level_data(df, features, args.year)
    print(f"地区层面数据维度：{region_df.shape}")

    print("正在进行 K-Means 聚类……")
    outputs = run_clustering(
        region_df=region_df,
        features=features,
        k_arg=args.k,
        max_k=args.max_k,
        random_state=args.random_state,
    )
    print(f"最终聚类数 K = {outputs['selected_k']}")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("正在保存表格结果……")
    save_tables(outputs, output_dir)

    print("正在保存图形结果……")
    save_figures(outputs, output_dir)

    print("正在保存文字说明……")
    save_markdown_summary(outputs, output_dir, args.year)

    print("\n聚类分析完成！结果已保存到：", output_dir.resolve())
    print("主要输出文件：")
    print("- carbon_city_cluster_results.xlsx：聚类结果汇总表")
    print("- cluster_result.csv：每个地区的聚类类别")
    print("- cluster_mean_by_class.csv：各类地区指标均值")
    print("- fig_01_elbow_method.png：肘部法图")
    print("- fig_02_silhouette_score.png：轮廓系数图")
    print("- fig_03_pca_cluster_scatter.png：PCA 聚类散点图")
    print("- fig_04_cluster_feature_heatmap.png：聚类指标热力图")
    print("- cluster_analysis_summary.md：可写入报告的结果说明")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("运行失败：", e, file=sys.stderr)
        sys.exit(1)
