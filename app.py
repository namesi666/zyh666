import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(page_title="二手车价格预测系统", page_icon="🚗", layout="wide")
st.title("🚗 基于机器学习的二手车价格预测系统")
st.write("上传 CSV 数据集，训练模型并预测二手车价格。")

file = st.file_uploader("上传二手车数据集（CSV）", type=["csv"])
if file is None:
    st.info("请上传 CSV 文件。数据至少需要包含一列售价和一列车辆特征。")
    st.stop()

try:
    try:
        df = pd.read_csv(file)
    except UnicodeDecodeError:
        file.seek(0)
        df = pd.read_csv(file, encoding="gbk")
except Exception as e:
    st.error(f"文件读取失败：{e}")
    st.stop()

df.columns = [str(c).strip() for c in df.columns]
st.subheader("数据预览")
st.dataframe(df.head(10), use_container_width=True)

default_target = "selling_price" if "selling_price" in df.columns else df.columns[-1]
target = st.selectbox("选择售价字段", df.columns.tolist(),
                      index=df.columns.tolist().index(default_target))

data = df.drop_duplicates().copy()
def to_num(s):
    return pd.to_numeric(
        s.astype(str).str.replace(",", "", regex=False)
         .str.extract(r"([-+]?\d*\.?\d+)")[0],
        errors="coerce"
    )

data[target] = to_num(data[target])
data = data.dropna(subset=[target])
data = data[data[target] > 0]

for c in ["year", "km_driven", "mileage", "engine", "max_power", "seats",
          "行驶里程", "上牌年份", "排量", "马力", "座位数"]:
    if c in data.columns:
        data[c] = to_num(data[c])

features = [c for c in data.columns if c != target and data[c].nunique(dropna=True) > 1]
if len(data) < 10 or not features:
    st.error("有效数据不足。请至少准备 10 条记录和一个有效车辆特征。")
    st.stop()

X, y = data[features], data[target]
num_cols = X.select_dtypes(include=["number"]).columns.tolist()
cat_cols = [c for c in X.columns if c not in num_cols]

num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")),
                     ("scaler", StandardScaler())])
cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                     ("onehot", OneHotEncoder(handle_unknown="ignore"))])
transformers = []
if num_cols:
    transformers.append(("num", num_pipe, num_cols))
if cat_cols:
    transformers.append(("cat", cat_pipe, cat_cols))
prep = ColumnTransformer(transformers=transformers)

if st.button("开始训练模型", type="primary"):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    algorithms = {
        "线性回归": LinearRegression(),
        "决策树回归": DecisionTreeRegressor(max_depth=12, random_state=42),
        "随机森林回归": RandomForestRegressor(
            n_estimators=200, random_state=42, n_jobs=-1
        )
    }
    rows, models = [], {}
    for name, algorithm in algorithms.items():
        pipe = Pipeline([("prep", prep), ("model", algorithm)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append({
            "模型": name,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            "R²": r2_score(y_test, pred)
        })
        models[name] = pipe

    scores = pd.DataFrame(rows).sort_values("RMSE")
    best_name = scores.iloc[0]["模型"]
    st.session_state["scores"] = scores
    st.session_state["best_model"] = models[best_name]
    st.session_state["best_name"] = best_name
    st.session_state["features"] = features
    st.session_state["num_cols"] = num_cols
    st.success(f"训练完成！最佳模型：{best_name}")

if "best_model" in st.session_state:
    st.subheader("模型评估")
    st.dataframe(st.session_state["scores"], use_container_width=True)
    st.bar_chart(st.session_state["scores"].set_index("模型")["RMSE"])

    st.subheader("车辆价格预测")
    values = {}
    left, right = st.columns(2)
    for i, col in enumerate(st.session_state["features"]):
        box = left if i % 2 == 0 else right
        if col in st.session_state["num_cols"]:
            vals = pd.to_numeric(data[col], errors="coerce").dropna()
            median = float(vals.median()) if len(vals) else 0.0
            lo = float(vals.min()) if len(vals) else 0.0
            hi = float(vals.max()) if len(vals) else max(1.0, median)
            if lo == hi:
                hi = lo + 1.0
            values[col] = box.number_input(
                col, min_value=lo, max_value=hi,
                value=min(max(median, lo), hi)
            )
        else:
            opts = data[col].dropna().astype(str).value_counts().index.tolist()
            if not opts:
                opts = ["未知"]
            values[col] = box.selectbox(col, opts)

    if st.button("预测价格", type="primary"):
        sample = pd.DataFrame([values], columns=st.session_state["features"])
        price = st.session_state["best_model"].predict(sample)[0]
        st.metric("预测二手车价格", f"{price:,.2f}")
        st.caption("预测结果仅供学习参考，实际价格受车况、地区和市场行情影响。")
