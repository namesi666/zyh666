# 二手车价格预测系统（网页部署版）

## 本地运行
1. 安装 Python 3.9+
2. 在项目目录执行：`pip install -r requirements.txt`
3. 执行：`streamlit run app.py`
4. 浏览器访问终端显示的地址，通常为 `http://localhost:8501`

## 发布为公开网址
1. 将 `app.py` 和 `requirements.txt` 上传到 GitHub 仓库根目录。
2. 登录 Streamlit Community Cloud。
3. 创建/部署应用，选择该 GitHub 仓库。
4. 主文件路径填写 `app.py`，点击 Deploy。
5. 部署完成后平台会生成可分享的网址。

## 数据要求
上传 CSV 文件，至少包含 10 条有效数据、一列售价字段及一列车辆特征。
