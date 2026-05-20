# -*- coding: utf-8 -*-
"""
从 ml_code.ipynb 提取整理的代码。
保留了数据读取、编码处理、可视化、Logistic 回归、随机森林和 SVM 建模流程。
"""

import math
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sn

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
os.makedirs("figures", exist_ok=True)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


# =========================
# 1. 数据读取与初步查看
# =========================

credit = pd.read_csv("credit.csv")
print(credit.head(2))

cat_cols = credit.select_dtypes(include="object").columns
unknown_count = credit[cat_cols].apply(
    lambda x: x.astype(str).str.lower().eq("unknown").sum()
)
print("\n各分类变量中 unknown 的数量：")
print(unknown_count)

for col in cat_cols:
    print(f"\n变量：{col}")
    print(credit[col].value_counts(dropna=False))

for col in cat_cols:
    if (credit[col].astype(str).str.lower() == "unknown").any():
        print("\n变量：", col)
        print(
            pd.crosstab(
                credit[col].astype(str).str.lower().eq("unknown"),
                credit["default"],
                normalize="index",
            )
        )

credit.info()


# =========================
# 2. 分类变量编码
# =========================

credit_encoded = credit.copy()

# default：1/2 转为 0/1，其中 1 表示违约
if set(credit_encoded["default"].dropna().unique()) == {1, 2}:
    credit_encoded["default"] = credit_encoded["default"].map({1: 0, 2: 1})
credit_encoded["default"] = credit_encoded["default"].astype(int)

# 有序变量编码；unknown 额外建立指示变量，并用 -1 占位
credit_encoded["checking_balance_unknown"] = (
    credit_encoded["checking_balance"] == "unknown"
).astype(int)
checking_map = {"< 0 DM": 0, "1 - 200 DM": 1, "> 200 DM": 2}
credit_encoded["checking_balance_ord"] = (
    credit_encoded["checking_balance"].map(checking_map).fillna(-1).astype(int)
)

credit_encoded["savings_balance_unknown"] = (
    credit_encoded["savings_balance"] == "unknown"
).astype(int)
savings_map = {"< 100 DM": 0, "101 - 500 DM": 1, "501 - 1000 DM": 2, "> 1000 DM": 3}
credit_encoded["savings_balance_ord"] = (
    credit_encoded["savings_balance"].map(savings_map).fillna(-1).astype(int)
)

employment_map = {
    "unemployed": 0,
    "0 - 1 yrs": 1,
    "1 - 4 yrs": 2,
    "4 - 7 yrs": 3,
    "> 7 yrs": 4,
}
credit_encoded["employment_length_ord"] = (
    credit_encoded["employment_length"].map(employment_map).astype(int)
)

property_map = {
    "unknown/none": 0,
    "other": 1,
    "building society savings": 2,
    "real estate": 3,
}
credit_encoded["property_ord"] = credit_encoded["property"].map(property_map).astype(int)

job_map = {
    "unemployed non-resident": 0,
    "unskilled resident": 1,
    "skilled employee": 2,
    "mangement self-employed": 3,
}
credit_encoded["job_ord"] = credit_encoded["job"].map(job_map).astype(int)

credit_encoded["telephone_bin"] = credit_encoded["telephone"].map({"none": 0, "yes": 1}).astype(int)
credit_encoded["foreign_worker_bin"] = (
    credit_encoded["foreign_worker"].map({"no": 0, "yes": 1}).astype(int)
)

nominal_cols = [
    "credit_history",
    "purpose",
    "personal_status",
    "other_debtors",
    "installment_plan",
    "housing",
]
credit_encoded = pd.get_dummies(
    credit_encoded,
    columns=nominal_cols,
    drop_first=True,
    dtype=int,
)

drop_cols = [
    "checking_balance",
    "savings_balance",
    "employment_length",
    "property",
    "job",
    "telephone",
    "foreign_worker",
]
credit_encoded = credit_encoded.drop(columns=drop_cols)

print("编码后数据维度：", credit_encoded.shape)
print("\n剩余 object 类型变量：")
print(credit_encoded.select_dtypes(include="object").columns)
print("\n编码后前5行：")
print(credit_encoded.head())

credit_encoded.to_csv("german_credit_encoded.csv", index=False, encoding="utf-8-sig")
print("\n已保存为 german_credit_encoded.csv")


# =========================
# 3. 描述性统计与可视化
# =========================

data = pd.read_csv("credit.csv")
df = data.copy()

cols = df.columns.tolist()
n_cols = 3
n_rows = math.ceil(len(cols) / n_cols)

fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 5 * n_rows))
axes = axes.flatten()

for i, col in enumerate(cols):
    ax = axes[i]

    if pd.api.types.is_numeric_dtype(df[col]):
        df[col].hist(ax=ax, bins=15, grid=False)
        ax.set_title(col)
        ax.set_xlabel(col)
        ax.set_ylabel("频数")
    else:
        value_counts = df[col].value_counts()
        value_counts.plot(kind="bar", ax=ax)
        ax.set_title(col)
        ax.set_xlabel(col)
        ax.set_ylabel("频数")
        ax.tick_params(axis="x", rotation=45)

    ax.grid(False)

for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
plt.savefig("figures/原始变量分布图_数值变量与分类变量.png", dpi=300, bbox_inches="tight")
plt.show()


# =========================
# 4. 相关性分析
# =========================

credit2 = pd.read_csv("german_credit_encoded.csv")
credit2.info()

numeric_data = credit2.select_dtypes(include=[np.number])
corr_matrix = numeric_data.corr()

corr_default = corr_matrix["default"].drop("default")
corr_default_sorted = corr_default.reindex(
    corr_default.abs().sort_values(ascending=False).index
)
corr_default_top20 = corr_default_sorted.head(20)

print("与 default 相关性绝对值最高的前20个变量：")
print(corr_default_top20)

corr_default_sorted.to_csv(
    "figures/变量与default相关系数排序.csv",
    encoding="utf-8-sig",
)

plt.figure(figsize=(10, 7))
y_pos = np.arange(len(corr_default_top20))
plt.barh(y_pos, corr_default_top20.values)
plt.yticks(y_pos, corr_default_top20.index)
plt.axvline(0, color="black", linewidth=0.8)
plt.xlabel("Pearson相关系数")
plt.ylabel("变量")
plt.title("与default相关性较高的前20个变量")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("figures/图3-相关系数_default前20变量.png", dpi=300, bbox_inches="tight")
plt.show()


# =========================
# 5. 训练集和测试集划分
# =========================

data = pd.read_csv("german_credit_encoded.csv")
print("数据维度：", data.shape)
print("变量列表：")
print(data.columns.tolist())

X = data.drop(columns=["default"])
y = data["default"].astype(int)

print("\n目标变量 default 分布：")
print(y.value_counts())
print("违约比例：", round(y.mean(), 4))

# 分层抽样保证训练集和测试集的违约比例接近
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

split_table = pd.DataFrame({
    "数据集": ["训练集", "测试集", "总体"],
    "样本数": [len(y_train), len(y_test), len(y)],
    "未违约数": [(y_train == 0).sum(), (y_test == 0).sum(), (y == 0).sum()],
    "违约数": [(y_train == 1).sum(), (y_test == 1).sum(), (y == 1).sum()],
    "违约比例": [y_train.mean(), y_test.mean(), y.mean()],
})
split_table.to_csv("train_test_default_distribution.csv", index=False, encoding="utf-8-sig")

print("\n训练集/测试集违约分布：")
print(split_table)


# =========================
# 6. Logistic 回归模型
# =========================

try:
    import statsmodels.api as sm
    HAS_STATSMODELS = True
except Exception:
    HAS_STATSMODELS = False

logit_pipe = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        penalty="l2",
        solver="liblinear",
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
    )),
])

# C 是正则化强度的倒数：C 越小，正则化越强
param_grid = {"model__C": [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10]}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    estimator=logit_pipe,
    param_grid=param_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1,
)

grid.fit(X_train, y_train)

best_model = grid.best_estimator_
print("\nLogistic 回归最优参数：", grid.best_params_)
print("交叉验证最佳 AUC：", round(grid.best_score_, 4))

cv_results = pd.DataFrame(grid.cv_results_)
cv_results.to_csv("figures/logistic_cv_results.csv", index=False, encoding="utf-8-sig")

y_prob = best_model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

cm = confusion_matrix(y_test, y_pred)
acc = accuracy_score(y_test, y_pred)
pre = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
auc = roc_auc_score(y_test, y_prob)

metrics = pd.DataFrame({
    "模型": ["Logistic回归"],
    "Accuracy": [acc],
    "Precision": [pre],
    "Recall": [rec],
    "F1": [f1],
    "AUC": [auc],
    "Threshold": [0.5],
    "Best_C": [grid.best_params_["model__C"]],
})
metrics.to_csv("figures/logistic_model_metrics.csv", index=False, encoding="utf-8-sig")

print("\n测试集混淆矩阵：")
print(cm)
print("\n测试集评价指标：")
print(metrics)
print("\n分类报告：")
print(classification_report(y_test, y_pred, target_names=["未违约", "违约"], zero_division=0))

plt.figure(figsize=(5.5, 4.5))
plt.imshow(cm, cmap=plt.cm.Blues)
plt.colorbar()
plt.title("Logistic回归混淆矩阵")
plt.xlabel("预测类别")
plt.ylabel("真实类别")
plt.xticks([0, 1], ["未违约", "违约"])
plt.yticks([0, 1], ["未违约", "违约"])

threshold = cm.max() / 2
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center",
            fontsize=12,
            color="white" if cm[i, j] > threshold else "black",
        )

plt.tight_layout()
plt.savefig("figures/logistic_confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.show()

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"Logistic回归 AUC={auc:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--", label="随机猜测")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate / Recall")
plt.title("Logistic回归 ROC 曲线")
plt.legend()
plt.tight_layout()
plt.savefig("figures/logistic_roc_curve.png", dpi=300, bbox_inches="tight")
plt.show()

coef = best_model.named_steps["model"].coef_[0]
coef_table = pd.DataFrame({
    "variable": X.columns,
    "coefficient": coef,
    "odds_ratio": np.exp(coef),
    "abs_coefficient": np.abs(coef),
}).sort_values("abs_coefficient", ascending=False)

coef_table["effect_direction"] = np.where(
    coef_table["odds_ratio"] > 1,
    "提高违约优势比/风险可能上升",
    "降低违约优势比/风险可能下降",
)
coef_table.to_csv("figures/logistic_coefficients_odds_ratio.csv", index=False, encoding="utf-8-sig")

print("\n系数绝对值最大的前20个变量：")
print(coef_table.head(20))

coef_top20 = coef_table.head(20).sort_values("coefficient")

plt.figure(figsize=(9, 7))
plt.barh(coef_top20["variable"], coef_top20["coefficient"])
plt.axvline(0, linewidth=0.8)
plt.xlabel("标准化后 Logistic 回归系数")
plt.ylabel("变量")
plt.title("Logistic回归系数绝对值前20变量")
plt.tight_layout()
plt.savefig("figures/logistic_coefficients_top20.png", dpi=300, bbox_inches="tight")
plt.show()

threshold_list = np.arange(0.1, 0.91, 0.01)
rows = []

for th in threshold_list:
    pred_th = (y_prob >= th).astype(int)
    rows.append({
        "threshold": th,
        "accuracy": accuracy_score(y_test, pred_th),
        "precision": precision_score(y_test, pred_th, zero_division=0),
        "recall": recall_score(y_test, pred_th, zero_division=0),
        "f1": f1_score(y_test, pred_th, zero_division=0),
    })

threshold_df = pd.DataFrame(rows)
threshold_df.to_csv("figures/logistic_threshold_search.csv", index=False, encoding="utf-8-sig")

best_f1_row = threshold_df.loc[threshold_df["f1"].idxmax()]
print("\nLogistic 回归使 F1 最大的阈值：")
print(best_f1_row)

plt.figure(figsize=(7, 5))
plt.plot(threshold_df["threshold"], threshold_df["precision"], label="Precision")
plt.plot(threshold_df["threshold"], threshold_df["recall"], label="Recall")
plt.plot(threshold_df["threshold"], threshold_df["f1"], label="F1")
plt.xlabel("分类阈值")
plt.ylabel("指标值")
plt.title("Logistic回归不同阈值下 Precision、Recall 与 F1")
plt.legend()
plt.tight_layout()
plt.savefig("figures/logistic_threshold_precision_recall_f1.png", dpi=300, bbox_inches="tight")
plt.show()


# =========================
# 7. 随机森林模型
# =========================

rf_model = RandomForestClassifier(
    random_state=42,
    class_weight="balanced",
    n_jobs=-1,
)

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [3, 5, None],
    "min_samples_leaf": [1, 3],
    "max_features": ["sqrt"],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    estimator=rf_model,
    param_grid=param_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=1,
)

grid.fit(X_train, y_train)
best_rf_model = grid.best_estimator_

print("\n随机森林最优参数：")
print(grid.best_params_)
print("\n交叉验证最佳 AUC：")
print(round(grid.best_score_, 4))

y_prob_rf = best_rf_model.predict_proba(X_test)[:, 1]
y_pred_rf = (y_prob_rf >= 0.5).astype(int)

cm_rf = confusion_matrix(y_test, y_pred_rf)
acc_rf = accuracy_score(y_test, y_pred_rf)
pre_rf = precision_score(y_test, y_pred_rf, zero_division=0)
rec_rf = recall_score(y_test, y_pred_rf, zero_division=0)
f1_rf = f1_score(y_test, y_pred_rf, zero_division=0)
auc_rf = roc_auc_score(y_test, y_prob_rf)

rf_metrics = pd.DataFrame({
    "模型": ["随机森林"],
    "Accuracy": [acc_rf],
    "Precision": [pre_rf],
    "Recall": [rec_rf],
    "F1": [f1_rf],
    "AUC": [auc_rf],
    "Threshold": [0.5],
    "Best_Params": [grid.best_params_],
})
rf_metrics.to_csv("figures/random_forest_model_metrics.csv", index=False, encoding="utf-8-sig")

print("\n随机森林测试集混淆矩阵：")
print(cm_rf)
print("\n随机森林测试集评价指标：")
print(rf_metrics)
print("\n随机森林分类报告：")
print(classification_report(y_test, y_pred_rf, target_names=["未违约", "违约"], zero_division=0))

plt.figure(figsize=(5.5, 4.5))
plt.imshow(cm_rf, cmap=plt.cm.Blues)
plt.colorbar()
plt.title("随机森林混淆矩阵")
plt.xlabel("预测类别")
plt.ylabel("真实类别")
plt.xticks([0, 1], ["未违约", "违约"])
plt.yticks([0, 1], ["未违约", "违约"])

threshold = cm_rf.max() / 2
for i in range(cm_rf.shape[0]):
    for j in range(cm_rf.shape[1]):
        plt.text(
            j,
            i,
            cm_rf[i, j],
            ha="center",
            va="center",
            fontsize=12,
            color="white" if cm_rf[i, j] > threshold else "black",
        )

plt.tight_layout()
plt.savefig("figures/random_forest_confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.show()

fpr_rf, tpr_rf, thresholds_rf = roc_curve(y_test, y_prob_rf)

plt.figure(figsize=(6, 5))
plt.plot(fpr_rf, tpr_rf, label=f"随机森林 AUC={auc_rf:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--", label="随机猜测")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate / Recall")
plt.title("随机森林 ROC 曲线")
plt.legend()
plt.tight_layout()
plt.savefig("figures/random_forest_roc_curve.png", dpi=300, bbox_inches="tight")
plt.show()

feature_importance = pd.DataFrame({
    "variable": X.columns,
    "importance": best_rf_model.feature_importances_,
}).sort_values("importance", ascending=False)

feature_importance.to_csv(
    "figures/random_forest_feature_importance.csv",
    index=False,
    encoding="utf-8-sig",
)

print("\n随机森林特征重要性前20个变量：")
print(feature_importance.head(20))

rf_importance_top20 = feature_importance.head(20).sort_values("importance")

plt.figure(figsize=(9, 7))
plt.barh(rf_importance_top20["variable"], rf_importance_top20["importance"])
plt.xlabel("特征重要性")
plt.ylabel("变量")
plt.title("随机森林特征重要性前20变量")
plt.tight_layout()
plt.savefig("figures/random_forest_feature_importance_top20.png", dpi=300, bbox_inches="tight")
plt.show()

threshold_list = np.arange(0.1, 0.91, 0.01)
rows = []

for th in threshold_list:
    pred_th = (y_prob_rf >= th).astype(int)
    rows.append({
        "threshold": th,
        "accuracy": accuracy_score(y_test, pred_th),
        "precision": precision_score(y_test, pred_th, zero_division=0),
        "recall": recall_score(y_test, pred_th, zero_division=0),
        "f1": f1_score(y_test, pred_th, zero_division=0),
    })

rf_threshold_df = pd.DataFrame(rows)
rf_threshold_df.to_csv("figures/random_forest_threshold_search.csv", index=False, encoding="utf-8-sig")

best_f1_row_rf = rf_threshold_df.loc[rf_threshold_df["f1"].idxmax()]
print("\n随机森林使 F1 最大的阈值：")
print(best_f1_row_rf)

plt.figure(figsize=(7, 5))
plt.plot(rf_threshold_df["threshold"], rf_threshold_df["precision"], label="Precision")
plt.plot(rf_threshold_df["threshold"], rf_threshold_df["recall"], label="Recall")
plt.plot(rf_threshold_df["threshold"], rf_threshold_df["f1"], label="F1")
plt.xlabel("分类阈值")
plt.ylabel("指标值")
plt.title("随机森林不同阈值下 Precision、Recall 与 F1")
plt.legend()
plt.tight_layout()
plt.savefig("figures/random_forest_threshold_precision_recall_f1.png", dpi=300, bbox_inches="tight")
plt.show()


# =========================
# 8. 支持向量机模型
# =========================

svm_pipe = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("model", SVC(
        probability=True,
        class_weight="balanced",
        random_state=42,
    )),
])

# SVM 对特征尺度敏感；probability=True 用于输出违约概率并绘制 ROC 曲线
param_grid = {
    "model__kernel": ["linear", "rbf"],
    "model__C": [0.1, 0.5, 1, 2, 5, 10],
    "model__gamma": ["scale", 0.01, 0.05, 0.1],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

svm_grid = GridSearchCV(
    estimator=svm_pipe,
    param_grid=param_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1,
)

svm_grid.fit(X_train, y_train)
best_svm_model = svm_grid.best_estimator_

print("\n支持向量机最优参数：")
print(svm_grid.best_params_)
print("\n交叉验证最佳 AUC：")
print(round(svm_grid.best_score_, 4))

svm_cv_results = pd.DataFrame(svm_grid.cv_results_)
svm_cv_results.to_csv("figures/svm_cv_results.csv", index=False, encoding="utf-8-sig")

y_prob_svm = best_svm_model.predict_proba(X_test)[:, 1]
y_pred_svm = (y_prob_svm >= 0.5).astype(int)

cm_svm = confusion_matrix(y_test, y_pred_svm)
acc_svm = accuracy_score(y_test, y_pred_svm)
pre_svm = precision_score(y_test, y_pred_svm, zero_division=0)
rec_svm = recall_score(y_test, y_pred_svm, zero_division=0)
f1_svm = f1_score(y_test, y_pred_svm, zero_division=0)
auc_svm = roc_auc_score(y_test, y_prob_svm)

svm_metrics = pd.DataFrame({
    "模型": ["支持向量机"],
    "Accuracy": [acc_svm],
    "Precision": [pre_svm],
    "Recall": [rec_svm],
    "F1": [f1_svm],
    "AUC": [auc_svm],
    "Threshold": [0.5],
    "Best_Params": [svm_grid.best_params_],
})
svm_metrics.to_csv("figures/svm_model_metrics.csv", index=False, encoding="utf-8-sig")

print("\n支持向量机测试集混淆矩阵：")
print(cm_svm)
print("\n支持向量机测试集评价指标：")
print(svm_metrics)
print("\n支持向量机分类报告：")
print(classification_report(y_test, y_pred_svm, target_names=["未违约", "违约"], zero_division=0))

plt.figure(figsize=(5.5, 4.5))
plt.imshow(cm_svm, cmap=plt.cm.Blues)
plt.colorbar()
plt.title("SVM混淆矩阵")
plt.xlabel("预测类别")
plt.ylabel("真实类别")
plt.xticks([0, 1], ["未违约", "违约"])
plt.yticks([0, 1], ["未违约", "违约"])

threshold = cm_svm.max() / 2
for i in range(cm_svm.shape[0]):
    for j in range(cm_svm.shape[1]):
        plt.text(
            j,
            i,
            cm_svm[i, j],
            ha="center",
            va="center",
            fontsize=12,
            color="white" if cm_svm[i, j] > threshold else "black",
        )

plt.tight_layout()
plt.savefig("figures/svm_confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.show()

fpr_svm, tpr_svm, thresholds_svm = roc_curve(y_test, y_prob_svm)

plt.figure(figsize=(6, 5))
plt.plot(fpr_svm, tpr_svm, label=f"支持向量机 AUC={auc_svm:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--", label="随机猜测")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate / Recall")
plt.title("支持向量机 ROC 曲线")
plt.legend()
plt.tight_layout()
plt.savefig("figures/svm_roc_curve.png", dpi=300, bbox_inches="tight")
plt.show()

threshold_list = np.arange(0.1, 0.91, 0.01)
rows = []

for th in threshold_list:
    pred_th = (y_prob_svm >= th).astype(int)
    rows.append({
        "threshold": th,
        "accuracy": accuracy_score(y_test, pred_th),
        "precision": precision_score(y_test, pred_th, zero_division=0),
        "recall": recall_score(y_test, pred_th, zero_division=0),
        "f1": f1_score(y_test, pred_th, zero_division=0),
    })

svm_threshold_df = pd.DataFrame(rows)
svm_threshold_df.to_csv("figures/svm_threshold_search.csv", index=False, encoding="utf-8-sig")

best_f1_row_svm = svm_threshold_df.loc[svm_threshold_df["f1"].idxmax()]
print("\n支持向量机使 F1 最大的阈值：")
print(best_f1_row_svm)

plt.figure(figsize=(7, 5))
plt.plot(svm_threshold_df["threshold"], svm_threshold_df["precision"], label="Precision")
plt.plot(svm_threshold_df["threshold"], svm_threshold_df["recall"], label="Recall")
plt.plot(svm_threshold_df["threshold"], svm_threshold_df["f1"], label="F1")
plt.xlabel("分类阈值")
plt.ylabel("指标值")
plt.title("支持向量机不同阈值下 Precision、Recall 与 F1")
plt.legend()
plt.tight_layout()
plt.savefig("figures/svm_threshold_precision_recall_f1.png", dpi=300, bbox_inches="tight")
plt.show()
