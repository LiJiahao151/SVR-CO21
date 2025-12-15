"""
CO2溶解度预测Streamlit应用
基于物理信息机器学习的CO2在CH4+C2H6混合溶剂中溶解度预测
支持Excel上传、手动列选择、单点预测和批量预测
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
import io
from datetime import datetime
warnings.filterwarnings('ignore')

# 设置页面配置
st.set_page_config(
    page_title="CO2溶解度预测系统",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #3B82F6;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .info-box {
        background-color: #F0F8FF;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #3B82F6;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .solubility-value {
        font-size: 1.2rem;
        font-weight: bold;
        color: #1E3A8A;
        text-align: center;
        padding: 0.5rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .batch-prediction-table {
        max-height: 400px;
        overflow-y: auto;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# 初始化session state
if 'trained_model' not in st.session_state:
    st.session_state.trained_model = None
if 'scaler_X' not in st.session_state:
    st.session_state.scaler_X = None
if 'scaler_y' not in st.session_state:
    st.session_state.scaler_y = None
if 'feature_names' not in st.session_state:
    st.session_state.feature_names = None
if 'co2_col' not in st.session_state:
    st.session_state.co2_col = None
if 'df' not in st.session_state:
    st.session_state.df = None
if 'batch_results' not in st.session_state:
    st.session_state.batch_results = None

# ============================================================================
# 辅助函数
# ============================================================================

def format_solubility(value):
    """格式化溶解度值为6位小数"""
    if pd.isna(value):
        return "NaN"
    return f"{value:.6f}"

def format_float(value, decimals=6):
    """格式化浮点数为指定小数位数"""
    if pd.isna(value):
        return "NaN"
    return f"{value:.{decimals}f}"

def create_excel_template(feature_names):
    """创建批量预测Excel模板"""
    template_df = pd.DataFrame(columns=feature_names)

    # 添加示例数据行
    example_data = {}
    for feature in feature_names:
        feature_lower = feature.lower()
        if 'temp' in feature_lower:
            example_data[feature] = [220.0, 240.0, 260.0]
        elif 'pressure' in feature_lower:
            example_data[feature] = [1500.0, 2500.0, 3500.0]
        elif 'ch4' in feature_lower or 'prime' in feature_lower:
            example_data[feature] = [0.3, 0.5, 0.7]
        else:
            example_data[feature] = [0.0, 0.0, 0.0]

    template_df = pd.DataFrame(example_data)

    # 创建Excel字节流
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        template_df.to_excel(writer, sheet_name='批量预测数据', index=False)

        # 添加说明工作表
        instructions = pd.DataFrame({
            '说明': [
                '1. 请勿修改列名',
                '2. 在对应列中输入数据',
                '3. 可以添加任意多行数据',
                '4. 保存后上传进行批量预测',
                f'5. 需要的特征列: {", ".join(feature_names)}'
            ]
        })
        instructions.to_excel(writer, sheet_name='使用说明', index=False)

    return output.getvalue()

# ============================================================================
# 数据加载函数
# ============================================================================

def load_data_from_file(uploaded_file):
    """从上传的文件加载数据"""
    try:
        if uploaded_file.name.endswith('.xlsx') or uploaded_file.name.endswith('.xls'):
            df = pd.read_excel(uploaded_file)
        elif uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        else:
            st.error("请上传Excel(.xlsx/.xls)或CSV(.csv)文件")
            return None

        st.success(f"✅ 数据加载成功！数据集形状: {df.shape}")
        return df
    except Exception as e:
        st.error(f"❌ 数据加载失败: {str(e)}")
        return None

def prepare_features(df, target_column):
    """准备特征和标签"""
    # 特征列：除了目标列之外的所有列
    feature_cols = [col for col in df.columns if col != target_column]

    if len(feature_cols) == 0:
        st.error("❌ 请至少选择一个特征列")
        return None, None, None, None

    X = df[feature_cols]
    y = df[target_column]

    return X, y, target_column, feature_cols

# ============================================================================
# 模型训练函数
# ============================================================================

def train_svr_model(X_train, y_train):
    """训练SVR模型"""
    with st.spinner("正在训练SVR模型..."):
        # 数据标准化
        scaler_X = StandardScaler()
        scaler_y = StandardScaler()

        X_train_scaled = scaler_X.fit_transform(X_train)
        y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()

        # 网格搜索寻找最佳参数
        param_grid = {
            'C': [0.1, 1.0, 10.0, 50.0],
            'gamma': [0.001, 0.01, 0.1, 0.5],
            'epsilon': [0.01, 0.1, 0.2]
        }

        svr = SVR(kernel='rbf')
        grid_search = GridSearchCV(svr, param_grid, cv=5, scoring='r2', n_jobs=-1, verbose=0)
        grid_search.fit(X_train_scaled, y_train_scaled)

        best_svr = grid_search.best_estimator_

        st.success(f"✅ 模型训练完成！最佳参数: {grid_search.best_params_}")
        st.info(f"📊 交叉验证最佳R²: {grid_search.best_score_:.4f}")

        return best_svr, scaler_X, scaler_y

# ============================================================================
# 物理约束模型
# ============================================================================

class PhysicsConstrainedSVR:
    """物理约束增强SVR模型"""
    def __init__(self, svr_model, scaler_X, scaler_y, feature_names):
        self.svr_model = svr_model
        self.scaler_X = scaler_X
        self.scaler_y = scaler_y
        self.feature_names = feature_names

        # 识别特征索引
        self.temp_idx = None
        self.pressure_idx = None
        self.x_prime_idx = None

        for i, name in enumerate(feature_names):
            name_lower = name.lower()
            if 'temp' in name_lower or 'temperature' in name_lower:
                self.temp_idx = i
            elif 'pressure' in name_lower or 'kpa' in name_lower:
                self.pressure_idx = i
            elif 'prime' in name_lower or 'x_' in name_lower:
                self.x_prime_idx = i

    def predict(self, X, correction_strength=0.1):
        """预测并应用物理约束"""
        # 基础预测
        X_scaled = self.scaler_X.transform(X)
        y_pred_scaled = self.svr_model.predict(X_scaled)
        y_pred = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()

        # 应用物理约束
        return self.apply_physics_constraints(X, y_pred, correction_strength)

    def apply_physics_constraints(self, X, y_pred, correction_strength=0.1):
        """应用物理约束"""
        y_corrected = y_pred.copy()

        if isinstance(X, pd.DataFrame):
            X_array = X.values
        else:
            X_array = X

        # 1. 单调性约束
        if self.temp_idx is not None and len(X_array) > 1:
            T = X_array[:, self.temp_idx]
            sorted_idx = np.argsort(T)
            T_sorted = T[sorted_idx]
            y_sorted = y_pred[sorted_idx]

            for i in range(1, len(T_sorted)):
                if T_sorted[i] > T_sorted[i-1] and y_sorted[i] < y_sorted[i-1]:
                    original_idx = sorted_idx[i]
                    correction = y_sorted[i-1] * 0.9 + y_sorted[i] * 0.1
                    y_corrected[original_idx] = (1 - correction_strength) * y_pred[original_idx] + correction_strength * correction

        # 2. 边界条件
        if self.x_prime_idx is not None:
            x_prime = X_array[:, self.x_prime_idx]

            # 纯甲烷边界
            mask_ch4 = (x_prime < 0.01)
            if np.sum(mask_ch4) > 0 and self.temp_idx is not None:
                T_ch4 = X_array[mask_ch4, self.temp_idx]
                x_co2_ch4_true = (-1.68105 + 0.034847*T_ch4 - 2.42185e-4*T_ch4**2 + 5.66534e-7*T_ch4**3) / 100
                y_corrected[mask_ch4] = (1 - correction_strength) * y_corrected[mask_ch4] + correction_strength * x_co2_ch4_true

            # 纯乙烷边界
            mask_c2h6 = (x_prime > 0.99)
            if np.sum(mask_c2h6) > 0 and self.temp_idx is not None:
                T_c2h6 = X_array[mask_c2h6, self.temp_idx]
                x_co2_c2h6_true = (-54.60048 + 0.90685*T_c2h6 - 0.00505*T_c2h6**2 + 9.43932e-6*T_c2h6**3) / 100
                y_corrected[mask_c2h6] = (1 - correction_strength) * y_corrected[mask_c2h6] + correction_strength * x_co2_c2h6_true

        # 3. 值域约束
        y_corrected = np.clip(y_corrected, 0, 0.5)

        return y_corrected

# ============================================================================
# 可视化函数
# ============================================================================

def plot_predictions_comparison(y_true, y_pred_svr, y_pred_physics):
    """绘制预测结果对比图"""
    fig = go.Figure()

    # 添加对角线
    min_val = min(np.min(y_true), np.min(y_pred_svr), np.min(y_pred_physics))
    max_val = max(np.max(y_true), np.max(y_pred_svr), np.max(y_pred_physics))

    fig.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode='lines',
        line=dict(color='black', dash='dash'),
        name='理想预测线'
    ))

    # 添加SVR预测点
    fig.add_trace(go.Scatter(
        x=y_true,
        y=y_pred_svr,
        mode='markers',
        name='SVR预测',
        marker=dict(color='blue', size=8),
        text=[f"真实值: {format_solubility(y_true[i])}<br>SVR预测: {format_solubility(y_pred_svr[i])}"
              for i in range(len(y_true))],
        hoverinfo='text'
    ))

    # 添加物理约束预测点
    fig.add_trace(go.Scatter(
        x=y_true,
        y=y_pred_physics,
        mode='markers',
        name='物理约束预测',
        marker=dict(color='red', size=8, symbol='x'),
        text=[f"真实值: {format_solubility(y_true[i])}<br>物理约束预测: {format_solubility(y_pred_physics[i])}"
              for i in range(len(y_true))],
        hoverinfo='text'
    ))

    fig.update_layout(
        title='预测结果对比',
        xaxis_title='真实值',
        yaxis_title='预测值',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=500,
        hovermode='closest'
    )

    return fig

def plot_residuals_distribution(y_true, y_pred_svr, y_pred_physics):
    """绘制残差分布图"""
    residuals_svr = y_pred_svr - y_true
    residuals_physics = y_pred_physics - y_true

    fig = go.Figure()

    fig.add_trace(go.Histogram(
        x=residuals_svr,
        name='SVR残差',
        opacity=0.7,
        nbinsx=20,
        marker_color='blue',
        hoverinfo='x+y'
    ))

    fig.add_trace(go.Histogram(
        x=residuals_physics,
        name='物理约束残差',
        opacity=0.7,
        nbinsx=20,
        marker_color='red',
        hoverinfo='x+y'
    ))

    fig.update_layout(
        title='残差分布对比',
        xaxis_title='残差',
        yaxis_title='频率',
        barmode='overlay',
        height=400
    )

    return fig

def plot_batch_predictions_distribution(predictions_df):
    """绘制批量预测结果分布图"""
    fig = go.Figure()

    fig.add_trace(go.Histogram(
        x=predictions_df['SVR预测值'],
        name='SVR预测分布',
        opacity=0.7,
        nbinsx=20,
        marker_color='blue',
        hoverinfo='x+y'
    ))

    fig.add_trace(go.Histogram(
        x=predictions_df['物理约束预测值'],
        name='物理约束预测分布',
        opacity=0.7,
        nbinsx=20,
        marker_color='red',
        hoverinfo='x+y'
    ))

    fig.update_layout(
        title='批量预测结果分布',
        xaxis_title='CO₂溶解度预测值',
        yaxis_title='频率',
        barmode='overlay',
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    return fig

def plot_batch_scatter(predictions_df):
    """绘制批量预测散点图"""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=range(len(predictions_df)),
        y=predictions_df['SVR预测值'],
        mode='markers+lines',
        name='SVR预测',
        marker=dict(color='blue', size=8),
        line=dict(color='blue', width=1),
        hoverinfo='text',
        text=[f"样本 {i+1}<br>SVR预测: {format_solubility(predictions_df['SVR预测值'].iloc[i])}"
              for i in range(len(predictions_df))]
    ))

    fig.add_trace(go.Scatter(
        x=range(len(predictions_df)),
        y=predictions_df['物理约束预测值'],
        mode='markers+lines',
        name='物理约束预测',
        marker=dict(color='red', size=8, symbol='x'),
        line=dict(color='red', width=1, dash='dash'),
        hoverinfo='text',
        text=[f"样本 {i+1}<br>物理约束预测: {format_solubility(predictions_df['物理约束预测值'].iloc[i])}"
              for i in range(len(predictions_df))]
    ))

    fig.update_layout(
        title='批量预测趋势对比',
        xaxis_title='样本序号',
        yaxis_title='CO₂溶解度预测值',
        height=400,
        hovermode='closest'
    )

    return fig

# ============================================================================
# 批量预测函数
# ============================================================================

def perform_batch_prediction(batch_df, feature_names, svr_model, scaler_X, scaler_y, physics_model, correction_strength=0.1):
    """执行批量预测"""
    try:
        # 检查列名是否匹配
        missing_cols = set(feature_names) - set(batch_df.columns)
        if missing_cols:
            st.error(f"❌ 批量数据缺少必要的列: {missing_cols}")
            return None

        # 提取特征数据
        X_batch = batch_df[feature_names]

        # SVR预测
        svr_pred = svr_model.predict(scaler_X.transform(X_batch))
        svr_pred = scaler_y.inverse_transform(svr_pred.reshape(-1, 1)).ravel()

        # 物理约束预测
        physics_pred = physics_model.predict(X_batch, correction_strength)

        # 创建结果DataFrame
        results_df = pd.DataFrame({
            **batch_df,
            'SVR预测值': svr_pred,
            '物理约束预测值': physics_pred,
            '差值': physics_pred - svr_pred,
            '相对变化(%)': ((physics_pred - svr_pred) / svr_pred * 100) if svr_pred.any() != 0 else 0
        })

        # 格式化数值列
        for col in ['SVR预测值', '物理约束预测值', '差值', '相对变化(%)']:
            results_df[col] = results_df[col].round(6)

        return results_df

    except Exception as e:
        st.error(f"❌ 批量预测失败: {str(e)}")
        return None

# ============================================================================
# Streamlit主应用
# ============================================================================

def main():
    # 应用标题
    st.markdown("<h1 class='main-header'>🌡️ CO2溶解度预测系统</h1>", unsafe_allow_html=True)
    st.markdown("### 基于物理信息机器学习(PIML)的CO₂在CH₄+C₂H₆混合溶剂中低温溶解度预测")

    # 创建侧边栏
    with st.sidebar:
        st.markdown("## 📁 数据上传与配置")

        # 文件上传
        uploaded_file = st.file_uploader(
            "上传Excel或CSV数据文件",
            type=['xlsx', 'xls', 'csv'],
            help="支持Excel(.xlsx/.xls)和CSV(.csv)格式"
        )

        if uploaded_file is not None:
            # 加载数据
            df = load_data_from_file(uploaded_file)

            if df is not None:
                st.session_state.df = df

                # 数据预览
                with st.expander("📊 数据预览"):
                    st.dataframe(df.head(), use_container_width=True)
                    st.write(f"数据集形状: {df.shape}")
                    st.write("列名:", list(df.columns))

                # 选择目标列
                st.markdown("## 🎯 选择目标变量")
                co2_col = st.selectbox(
                    "选择CO2溶解度列（输出变量）:",
                    df.columns,
                    index=len(df.columns)-1 if len(df.columns) > 0 else 0,
                    help="选择你要预测的CO2溶解度列"
                )
                st.session_state.co2_col = co2_col

                # 选择特征列
                st.markdown("## 🔧 选择特征变量")
                available_features = [col for col in df.columns if col != co2_col]

                if len(available_features) > 0:
                    selected_features = st.multiselect(
                        "选择特征列（输入变量）:",
                        available_features,
                        default=available_features[:min(3, len(available_features))],
                        help="选择用于预测的特征列"
                    )

                    if selected_features:
                        X = df[selected_features]
                        y = df[co2_col]
                        st.session_state.X = X
                        st.session_state.y = y
                        st.session_state.feature_names = selected_features

                        st.info(f"✅ 已选择: {len(selected_features)}个特征")

                        # 模型训练选项
                        st.markdown("## 🤖 模型训练配置")
                        test_size = st.slider("测试集比例", 0.1, 0.5, 0.3, 0.05)
                        random_state = st.number_input("随机种子", 0, 1000, 42)

                        if st.button("🚀 开始训练模型", type="primary"):
                            # 分割数据
                            X_train, X_test, y_train, y_test = train_test_split(
                                X, y, test_size=test_size, random_state=random_state
                            )

                            # 保存测试数据
                            st.session_state.X_test = X_test
                            st.session_state.y_test = y_test

                            # 训练模型
                            svr_model, scaler_X, scaler_y = train_svr_model(X_train, y_train)

                            # 保存到session state
                            st.session_state.trained_model = svr_model
                            st.session_state.scaler_X = scaler_X
                            st.session_state.scaler_y = scaler_y

                            st.success("✅ 模型训练完成并保存！")
                else:
                    st.error("❌ 没有可用的特征列，请检查数据")

        # 预测设置
        st.markdown("## ⚙️ 物理约束设置")
        correction_strength = st.slider(
            "物理约束强度",
            min_value=0.0,
            max_value=1.0,
            value=0.1,
            step=0.05,
            help="控制物理约束的强度，0表示无约束，1表示完全约束"
        )

    # 主内容区 - 使用4个选项卡
    tab1, tab2, tab3, tab4 = st.tabs(["📊 数据探索", "📈 模型评估", "🔮 单点预测", "📋 批量预测"])

    with tab1:
        st.markdown("<h3 class='sub-header'>数据探索与分析</h3>", unsafe_allow_html=True)

        if st.session_state.df is not None:
            df = st.session_state.df

            # 数据概览
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("总样本数", len(df))
            with col2:
                st.metric("特征数量", len(df.columns) - 1)
            with col3:
                st.metric("目标变量", st.session_state.co2_col if st.session_state.co2_col else "未选择")

            # 数据可视化
            st.markdown("#### 数据分布可视化")
            if st.session_state.co2_col:
                selected_feature = st.selectbox(
                    "选择特征列:",
                    [col for col in df.columns if col != st.session_state.co2_col],
                    key="feature_select_1"
                )

                fig = px.scatter(df, x=selected_feature, y=st.session_state.co2_col,
                               title=f"{selected_feature} vs {st.session_state.co2_col}")
                st.plotly_chart(fig, use_container_width=True)

            # 相关性热力图
            st.markdown("#### 特征相关性热力图")
            if len(df.columns) > 1:
                corr_matrix = df.corr()
                fig = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                              title="特征相关性矩阵", color_continuous_scale='RdBu')
                st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown("<h3 class='sub-header'>模型训练与评估</h3>", unsafe_allow_html=True)

        if st.session_state.trained_model is not None:
            # 模型性能评估
            X_test = st.session_state.X_test
            y_test = st.session_state.y_test

            # 基础预测
            svr_pred = st.session_state.trained_model.predict(
                st.session_state.scaler_X.transform(X_test)
            )
            svr_pred = st.session_state.scaler_y.inverse_transform(
                svr_pred.reshape(-1, 1)
            ).ravel()

            # 物理约束预测
            physics_model = PhysicsConstrainedSVR(
                st.session_state.trained_model,
                st.session_state.scaler_X,
                st.session_state.scaler_y,
                st.session_state.feature_names
            )
            physics_pred = physics_model.predict(X_test, correction_strength)

            # 计算指标
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                svr_r2 = r2_score(y_test, svr_pred)
                st.metric("SVR R²", f"{svr_r2:.6f}")
            with col2:
                physics_r2 = r2_score(y_test, physics_pred)
                st.metric("物理约束 R²", f"{physics_r2:.6f}")
            with col3:
                improvement = physics_r2 - svr_r2
                st.metric("改进量", f"{improvement:+.6f}",
                         delta_color="inverse" if improvement < 0 else "normal")
            with col4:
                svr_mae = mean_absolute_error(y_test, svr_pred)
                st.metric("SVR MAE", f"{svr_mae:.6f}")

            # 可视化
            st.markdown("#### 预测结果对比")
            fig = plot_predictions_comparison(y_test.values, svr_pred, physics_pred)
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("#### 残差分布")
            fig2 = plot_residuals_distribution(y_test.values, svr_pred, physics_pred)
            st.plotly_chart(fig2, use_container_width=True)

            # 显示详细预测结果
            st.markdown("#### 详细预测结果")
            results_df = pd.DataFrame({
                '真实值': y_test.values,
                'SVR预测值': svr_pred,
                '物理约束预测值': physics_pred,
                'SVR残差': svr_pred - y_test.values,
                '物理约束残差': physics_pred - y_test.values
            })

            st.dataframe(results_df.head(10).style.format("{:.6f}"), use_container_width=True)

        else:
            st.info("📢 请先上传数据并训练模型")

    with tab3:
        st.markdown("<h3 class='sub-header'>单点预测</h3>", unsafe_allow_html=True)

        if st.session_state.trained_model is not None and st.session_state.feature_names is not None:
            st.markdown("#### 输入预测参数")

            # 创建输入表单
            input_data = {}
            cols = st.columns(3)

            for i, feature in enumerate(st.session_state.feature_names):
                with cols[i % 3]:
                    # 智能设置默认值
                    feature_lower = feature.lower()

                    if 'temp' in feature_lower:
                        default_val = 220.0
                        min_val = 160.0
                        max_val = 280.0
                    elif 'pressure' in feature_lower:
                        default_val = 2500.0
                        min_val = 800.0
                        max_val = 5000.0
                    elif 'ch4' in feature_lower:
                        default_val = 0.5
                        min_val = 0.0
                        max_val = 1.0
                    elif 'prime' in feature_lower:
                        default_val = 0.5
                        min_val = 0.0
                        max_val = 1.0
                    else:
                        default_val = 0.0
                        min_val = -1000.0
                        max_val = 1000.0

                    input_data[feature] = st.number_input(
                        f"{feature}",
                        value=float(default_val),
                        min_value=float(min_val),
                        max_value=float(max_val),
                        step=0.01,
                        format="%.4f",
                        key=f"single_{feature}"
                    )

            if st.button("🔮 进行预测", type="primary", key="single_predict"):
                # 准备输入数据
                input_df = pd.DataFrame([input_data])

                # SVR预测
                svr_pred = st.session_state.trained_model.predict(
                    st.session_state.scaler_X.transform(input_df)
                )
                svr_pred = st.session_state.scaler_y.inverse_transform(
                    svr_pred.reshape(-1, 1)
                )[0][0]

                # 物理约束预测
                physics_model = PhysicsConstrainedSVR(
                    st.session_state.trained_model,
                    st.session_state.scaler_X,
                    st.session_state.scaler_y,
                    st.session_state.feature_names
                )
                physics_pred = physics_model.predict(input_df, correction_strength)[0]

                # 显示结果
                st.markdown("### 🎯 预测结果")

                col1, col2 = st.columns(2)
                with col1:
                    st.metric("SVR预测值", f"{svr_pred:.6f}")
                with col2:
                    st.metric("物理约束预测值", f"{physics_pred:.6f}")

                # 显示输入参数
                st.markdown("### 📋 输入参数")
                params_df = pd.DataFrame([input_data]).T
                params_df.columns = ['参数值']
                st.dataframe(params_df.style.format("{:.4f}"), use_container_width=True)

        else:
            st.info("📢 请先训练模型以进行单点预测")

    with tab4:
        st.markdown("<h3 class='sub-header'>批量预测</h3>", unsafe_allow_html=True)

        if st.session_state.trained_model is not None and st.session_state.feature_names is not None:

            # 模板下载
            st.markdown("#### 📥 下载批量预测模板")
            template_data = create_excel_template(st.session_state.feature_names)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            st.download_button(
                label="📄 下载Excel模板",
                data=template_data,
                file_name=f"批量预测模板_{timestamp}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                help="下载包含示例数据的Excel模板，按照模板格式填写数据后上传"
            )

            # 批量数据上传
            st.markdown("#### 📤 上传批量预测数据")
            batch_file = st.file_uploader(
                "上传批量预测Excel文件",
                type=['xlsx', 'xls'],
                key="batch_uploader",
                help="请使用下载的模板格式，确保列名匹配"
            )

            if batch_file is not None:
                try:
                    batch_df = pd.read_excel(batch_file)

                    # 检查数据
                    if len(batch_df) == 0:
                        st.warning("⚠️ 上传的文件为空，请检查数据")
                    else:
                        st.success(f"✅ 批量数据加载成功！共 {len(batch_df)} 行数据")

                        # 显示数据预览
                        with st.expander("📋 批量数据预览"):
                            st.dataframe(batch_df.head(), use_container_width=True)

                        # 执行批量预测按钮
                        if st.button("🚀 执行批量预测", type="primary", key="batch_predict"):
                            with st.spinner("正在执行批量预测..."):
                                # 创建物理约束模型
                                physics_model = PhysicsConstrainedSVR(
                                    st.session_state.trained_model,
                                    st.session_state.scaler_X,
                                    st.session_state.scaler_y,
                                    st.session_state.feature_names
                                )

                                # 执行批量预测
                                results_df = perform_batch_prediction(
                                    batch_df,
                                    st.session_state.feature_names,
                                    st.session_state.trained_model,
                                    st.session_state.scaler_X,
                                    st.session_state.scaler_y,
                                    physics_model,
                                    correction_strength
                                )

                                if results_df is not None:
                                    st.session_state.batch_results = results_df

                                    # 显示统计信息
                                    st.markdown("#### 📊 批量预测统计")
                                    stats_cols = st.columns(4)
                                    with stats_cols[0]:
                                        st.metric("总样本数", len(results_df))
                                    with stats_cols[1]:
                                        avg_svr = results_df['SVR预测值'].mean()
                                        st.metric("SVR预测均值", f"{avg_svr:.6f}")
                                    with stats_cols[2]:
                                        avg_physics = results_df['物理约束预测值'].mean()
                                        st.metric("物理约束预测均值", f"{avg_physics:.6f}")
                                    with stats_cols[3]:
                                        avg_improvement = results_df['差值'].mean()
                                        st.metric("平均改进量", f"{avg_improvement:+.6f}")

                                    # 显示结果表格
                                    st.markdown("#### 📋 批量预测结果")
                                    st.markdown('<div class="batch-prediction-table">', unsafe_allow_html=True)
                                    st.dataframe(results_df.style.format("{:.6f}"), use_container_width=True)
                                    st.markdown('</div>', unsafe_allow_html=True)

                                    # 可视化
                                    st.markdown("#### 📈 预测结果可视化")

                                    tab_vis1, tab_vis2 = st.tabs(["分布图", "趋势图"])

                                    with tab_vis1:
                                        fig_dist = plot_batch_predictions_distribution(results_df)
                                        st.plotly_chart(fig_dist, use_container_width=True)

                                    with tab_vis2:
                                        fig_trend = plot_batch_scatter(results_df)
                                        st.plotly_chart(fig_trend, use_container_width=True)

                                    # 下载结果
                                    st.markdown("#### 💾 下载预测结果")
                                    download_col1, download_col2 = st.columns(2)

                                    with download_col1:
                                        csv_data = results_df.to_csv(index=False).encode('utf-8')
                                        st.download_button(
                                            label="📥 下载CSV格式",
                                            data=csv_data,
                                            file_name=f"批量预测结果_{timestamp}.csv",
                                            mime="text/csv"
                                        )

                                    with download_col2:
                                        excel_buffer = io.BytesIO()
                                        with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
                                            results_df.to_excel(writer, sheet_name='预测结果', index=False)
                                            # 添加统计信息工作表
                                            stats_summary = pd.DataFrame({
                                                '统计项': ['总样本数', 'SVR预测均值', '物理约束预测均值', '平均改进量'],
                                                '数值': [len(results_df), avg_svr, avg_physics, avg_improvement]
                                            })
                                            stats_summary.to_excel(writer, sheet_name='统计信息', index=False)

                                        excel_data = excel_buffer.getvalue()
                                        st.download_button(
                                            label="📥 下载Excel格式",
                                            data=excel_data,
                                            file_name=f"批量预测结果_{timestamp}.xlsx",
                                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                                        )

                                    st.success("✅ 批量预测完成！")

                except Exception as e:
                    st.error(f"❌ 批量数据加载失败: {str(e)}")

            # 显示历史结果
            if st.session_state.batch_results is not None:
                st.markdown("---")
                st.markdown("#### 📚 历史批量预测结果")
                if st.button("🔄 查看上次预测结果"):
                    st.dataframe(st.session_state.batch_results.head(10).style.format("{:.6f}"),
                                use_container_width=True)

        else:
            st.info("📢 请先训练模型以进行批量预测")

            if st.session_state.trained_model is None:
                st.markdown("""
                **操作步骤:**
                1. 在侧边栏上传训练数据
                2. 选择目标变量（CO2溶解度列）
                3. 选择特征变量（输入列）
                4. 点击"开始训练模型"
                5. 训练完成后即可使用批量预测功能
                """)

if __name__ == "__main__":
    main()