# -*- coding: utf-8 -*-
"""
Logistic 回归：德国信用数据集违约预测
适用文件：
1. 已编码数据：german_credit_encoded.csv
2. 或原始数据：credit.csv（本脚本会自动完成与你当前报告一致的编码）

输出：
- figures/logistic_confusion_matrix.png
- figures/logistic_roc_curve.png
- figures/logistic_coefficients_top20.png
- figures/logistic_threshold_search.csv
- figures/logistic_model_metrics.csv
- figures/logistic_coefficients_odds_ratio.csv
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    classification_report
)

# statsmodels 用于输出 p 值、标准误和置信区间
# 如果没有安装，可以先运行：pip install statsmodels
try:
    import statsmodels.api as sm
    HAS_STATSMODELS = True
except Exception:
    HAS_STATSMODELS = False

os.makedirs("figures", exist_ok=True)


# =====================================================
# 1. 数据读取与编码
# =====================================================

def encode_credit_data(raw_path="credit.csv", save_path="german_credit_encoded.csv"):
    """按照报告中的方案，对原始 German Credit 数据进行编码。"""
    credit = pd.read_csv(raw_path)
    credit_encoded = credit.copy()

    # ---------- 1. 因变量 default 编码 ----------
    # 如果 default 原本为 1/2：1=good credit，2=bad credit
    # 转换为 0=未违约，1=违约
    if set(credit_encoded["default"].dropna().unique()) == {1, 2}:
        credit_encoded["default"] = credit_encoded["default"].map({1: 0, 2: 1})
    credit_encoded["default"] = credit_encoded["default"].astype(int)

    # ---------- 2. checking_balance：有序编码 + unknown 指示变量 ----------
    credit_encoded["checking_balance_unknown"] = (
        credit_encoded["checking_balance"] == "unknown"
    ).astype(int)

    checking_map = {
        "< 0 DM": 0,
        "1 - 200 DM": 1,
        "> 200 DM": 2
    }
    credit_encoded["checking_balance_ord"] = (
        credit_encoded["checking_balance"].map(checking_map).fillna(-1).astype(int)
    )

    # ---------- 3. savings_balance：有序编码 + unknown 指示变量 ----------
    credit_encoded["savings_balance_unknown"] = (
        credit_encoded["savings_balance"] == "unknown"
    ).astype(int)

    savings_map = {
        "< 100 DM": 0,
        "101 - 500 DM": 1,
        "501 - 1000 DM": 2,
        "> 1000 DM": 3
    }
    credit_encoded["savings_balance_ord"] = (
        credit_encoded["savings_balance"].map(savings_map).fillna(-1).astype(int)
    )

    # ---------- 4. employment_length：有序编码 ----------
    employment_map = {
        "unemployed": 0,
        "0 - 1 yrs": 1,
        "1 - 4 yrs": 2,
        "4 - 7 yrs": 3,
        "> 7 yrs": 4
    }
    credit_encoded["employment_length_ord"] = (
        credit_encoded["employment_length"].map(employment_map).astype(int)
    )

    # ---------- 5. property：有序编码 ----------
    property_map = {
        "unknown/none": 0,
        "other": 1,
        "building society savings": 2,
        "real estate": 3
    }
    credit_encoded["property_ord"] = credit_encoded["property"].map(property_map).astype(int)

    # ---------- 6. job：有序编码 ----------
    # 数据中可能是 mangement self-employed，也可能是 management self-employed
    job_map = {
        "unemployed non-resident": 0,
        "unskilled resident": 1,
        "skilled employee": 2,
        "mangement self-employed": 3,
        "management self-employed": 3
    }
    credit_encoded["job_ord"] = credit_encoded["job"].map(job_map).astype(int)

    # ---------- 7. 二分类变量 ----------
    credit_encoded["telephone_bin"] = credit_encoded["telephone"].map({"none": 0, "yes": 1}).astype(int)
    credit_encoded["foreign_worker_bin"] = credit_encoded["foreign_worker"].map({"no": 0, "yes": 1}).astype(int)

    # ---------- 8. 无序分类变量 One-Hot 编码 ----------
    nominal_cols = [
        "credit_history",
        "purpose",
        "personal_status",
        "other_debtors",
        "installment_plan",
        "housing"
    ]
    credit_encoded = pd.get_dummies(
        credit_encoded,
        columns=nominal_cols,
        drop_first=True,
        dtype=int
    )

    # ---------- 9. 删除原始分类变量 ----------
    drop_cols = [
        "checking_balance",
        "savings_balance",
        "employment_length",
        "property",
        "job",
        "telephone",
        "foreign_worker"
    ]
    credit_encoded = credit_encoded.drop(columns=drop_cols)

    # ---------- 10. 检查是否还有非数值型变量 ----------
    object_cols = credit_encoded.select_dtypes(include="object").columns.tolist()
    if object_cols:
        raise ValueError(f"编码后仍存在 object 类型变量：{object_cols}")

    credit_encoded.to_csv(save_path, index=False, encoding="utf-8-sig")
    return credit_encoded


if os.path.exists("german_credit_encoded.csv"):
    data = pd.read_csv("german_credit_encoded.csv")
elif os.path.exists("credit.csv"):
    data = encode_credit_data("credit.csv", "german_credit_encoded.csv")
else:
    raise FileNotFoundError("请将 credit.csv 或 german_credit_encoded.csv 放在当前工作目录下。")

print("数据维度：", data.shape)
print("变量列表：")
print(data.columns.tolist())

# =====================================================
# 2. 划分自变量和因变量
# =====================================================

X = data.drop(columns=["default"])
y = data["default"].astype(int)

print("\n目标变量 default 分布：")
print(y.value_counts())
print("违约比例：", round(y.mean(), 4))

# 8:2 分层抽样，保证训练集和测试集中违约比例接近
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

split_table = pd.DataFrame({
    "数据集": ["训练集", "测试集", "总体"],
    "样本数": [len(y_train), len(y_test), len(y)],
    "未违约数": [(y_train == 0).sum(), (y_test == 0).sum(), (y == 0).sum()],
    "违约数": [(y_train == 1).sum(), (y_test == 1).sum(), (y == 1).sum()],
    "违约比例": [y_train.mean(), y_test.mean(), y.mean()]
})
split_table.to_csv("figures/train_test_default_distribution.csv", index=False, encoding="utf-8-sig")
print("\n训练集/测试集违约分布：")
print(split_table)


# =====================================================
# 3. 建立 Logistic 回归模型
# =====================================================

# Logistic 回归对特征尺度较敏感，特别是在使用正则化时，应先标准化。
# class_weight='balanced' 用于缓解违约样本较少造成的类别不平衡。
# 如果想和普通模型比较，也可以把 class_weight 改成 None。
logit_pipe = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        penalty="l2",
        solver="liblinear",
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ))
])

# 使用交叉验证选择正则化参数 C
# C 是正则化强度的倒数：C 越小，正则化越强；C 越大，正则化越弱。
param_grid = {
    "model__C": [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10]
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    estimator=logit_pipe,
    param_grid=param_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1
)

grid.fit(X_train, y_train)

best_model = grid.best_estimator_
print("\n最优参数：", grid.best_params_)
print("交叉验证最佳 AUC：", round(grid.best_score_, 4))

cv_results = pd.DataFrame(grid.cv_results_)
cv_results.to_csv("figures/logistic_cv_results.csv", index=False, encoding="utf-8-sig")


# =====================================================
# 4. 测试集预测与评价
# =====================================================

# 预测违约概率
# predict_proba[:, 1] 表示 default=1，即违约的概率

y_prob = best_model.predict_proba(X_test)[:, 1]

# 默认阈值 0.5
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
    "Best_C": [grid.best_params_["model__C"]]
})
metrics.to_csv("figures/logistic_model_metrics.csv", index=False, encoding="utf-8-sig")

print("\n测试集混淆矩阵：")
print(cm)
print("\n测试集评价指标：")
print(metrics)
print("\n分类报告：")
print(classification_report(y_test, y_pred, target_names=["未违约", "违约"], zero_division=0))


# =====================================================
# 5. 绘制混淆矩阵
# =====================================================

plt.figure(figsize=(5.5, 4.5))
plt.imshow(cm)
plt.title("Logistic回归混淆矩阵")
plt.xlabel("预测类别")
plt.ylabel("真实类别")
plt.xticks([0, 1], ["未违约", "违约"])
plt.yticks([0, 1], ["未违约", "违约"])

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=12)

plt.tight_layout()
plt.savefig("figures/logistic_confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.show()


# =====================================================
# 6. 绘制 ROC 曲线
# =====================================================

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


# =====================================================
# 7. 系数与 OR 值解释
# =====================================================

# 取出标准化后的 Logistic 回归系数
coef = best_model.named_steps["model"].coef_[0]
coef_table = pd.DataFrame({
    "variable": X.columns,
    "coefficient": coef,
    "odds_ratio": np.exp(coef),
    "abs_coefficient": np.abs(coef)
}).sort_values("abs_coefficient", ascending=False)

# 根据 OR 值给出方向解释
coef_table["effect_direction"] = np.where(
    coef_table["odds_ratio"] > 1,
    "提高违约优势比/风险可能上升",
    "降低违约优势比/风险可能下降"
)

coef_table.to_csv("figures/logistic_coefficients_odds_ratio.csv", index=False, encoding="utf-8-sig")

print("\n系数绝对值最大的前20个变量：")
print(coef_table.head(20))

# 绘制系数绝对值前20变量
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


# =====================================================
# 8. 阈值调整：寻找更适合信用风险识别的阈值
# =====================================================

threshold_list = np.arange(0.1, 0.91, 0.01)
rows = []
for th in threshold_list:
    pred_th = (y_prob >= th).astype(int)
    rows.append({
        "threshold": th,
        "accuracy": accuracy_score(y_test, pred_th),
        "precision": precision_score(y_test, pred_th, zero_division=0),
        "recall": recall_score(y_test, pred_th, zero_division=0),
        "f1": f1_score(y_test, pred_th, zero_division=0)
    })

threshold_df = pd.DataFrame(rows)
threshold_df.to_csv("figures/logistic_threshold_search.csv", index=False, encoding="utf-8-sig")

best_f1_row = threshold_df.loc[threshold_df["f1"].idxmax()]
print("\n使 F1 最大的阈值：")
print(best_f1_row)

plt.figure(figsize=(7, 5))
plt.plot(threshold_df["threshold"], threshold_df["precision"], label="Precision")
plt.plot(threshold_df["threshold"], threshold_df["recall"], label="Recall")
plt.plot(threshold_df["threshold"], threshold_df["f1"], label="F1")
plt.xlabel("分类阈值")
plt.ylabel("指标值")
plt.title("不同阈值下 Precision、Recall 与 F1")
plt.legend()
plt.tight_layout()
plt.savefig("figures/logistic_threshold_precision_recall_f1.png", dpi=300, bbox_inches="tight")
plt.show()


# =====================================================
# 9. 使用 statsmodels 输出显著性检验结果（可选）
# =====================================================

if HAS_STATSMODELS:
    # statsmodels 不会自动标准化，这里手动对训练集和测试集进行同样标准化。
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )
    X_train_sm = sm.add_constant(X_train_scaled)

    try:
        sm_model = sm.Logit(y_train, X_train_sm)
        sm_result = sm_model.fit(disp=False, maxiter=1000)

        sm_table = pd.DataFrame({
            "variable": sm_result.params.index,
            "coef": sm_result.params.values,
            "std_err": sm_result.bse.values,
            "z_value": sm_result.tvalues.values,
            "p_value": sm_result.pvalues.values,
            "odds_ratio": np.exp(sm_result.params.values)
        })
        conf = sm_result.conf_int()
        sm_table["conf_low"] = conf[0].values
        sm_table["conf_high"] = conf[1].values
        sm_table["OR_conf_low"] = np.exp(conf[0].values)
        sm_table["OR_conf_high"] = np.exp(conf[1].values)

        sm_table.to_csv("figures/logistic_statsmodels_significance.csv", index=False, encoding="utf-8-sig")
        print("\nstatsmodels 显著性结果已保存：figures/logistic_statsmodels_significance.csv")
        print(sm_table.sort_values("p_value").head(20))

    except Exception as e:
        print("\nstatsmodels 拟合失败，常见原因是变量过多、完全分离或多重共线性。")
        print("错误信息：", e)
else:
    print("\n未安装 statsmodels，跳过显著性检验部分。")


# =====================================================
# 10. 可直接写入报告的简短输出模板
# =====================================================

print("\n【报告写作提示】")
print("1. Logistic 回归输出的是违约概率，可以根据 0.5 或业务阈值转化为违约/未违约类别。")
print("2. Accuracy 不能单独作为信用风险模型好坏的依据，应重点结合 Recall、F1 和 AUC。")
print("3. 系数为正表示变量会提高违约对数优势比，OR>1 表示违约优势比上升。")
print("4. 系数为负表示变量会降低违约对数优势比，OR<1 表示违约优势比下降。")
print("5. 可将系数绝对值前20变量与前文相关性分析结果进行对照解释。")
