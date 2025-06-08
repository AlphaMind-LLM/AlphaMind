import inspect
import numpy as np
from operators import ts_std_dev, ts_delta, ts_corr, ts_min, divide, add, multiply, log, adv, subtract

def factor_0256(data, **kwargs):
    """
    数学表达式: (-1 * rank(add(divide(ts_std_dev(multiply(returns, log(adv(vol, 30))), 25), ts_std_dev(subtract(high, low), 25)), multiply(ts_delta(divide(close, pre_close), 15), ts_corr(ts_min(open, 20), ts_corr(turnover_ratio, vol, 10), 25)))))
    中文描述: 该创新性因子 'VolatilityTrendConfidenceBeta' 旨在通过融合更长期的波动率、日内价格突破信号、以及多维度成交量与活跃度协同关系，以稳健地识别市场中的趋势信心和潜在反转机会。它在之前因子的基础上进行了全面优化，以进一步降低与现有因子的相关性并提升解释力：

    1. 长期复合波动率比率（创新与优化）：分子计算 '收益率乘以过去30日平均成交量对数' 的25日标准差 `ts_std_dev(multiply(returns, log(adv(vol, 30))), 25)`。这引入了更长期的成交量平均信息（30日），并通过对数处理进一步平滑极端成交量的影响，旨在衡量长期内收益率与经平滑处理的成交额的复合波动强度。分母计算 '最高价与最低价之差' 的25日标准差 `ts_std_dev(subtract(high, low), 25)`，直接反映了日内价格区间的长期波动性。时间窗口从20日增加到25日，以捕获更稳定、更长期的波动趋势。

    2. 价格突破趋势与多重活跃度相关性（创新与优化）：趋势衡量部分从 '收盘价与开盘价比值的变化' 修正为 '收盘价与昨日收盘价比值的变化' `ts_delta(divide(close, pre_close), 15)`，这更直接地反映了价格突破或回撤的趋势，并将其时间窗口增加到15日。相关性部分将 '过去20日开盘价的最小值' 与 '换手率和成交量的10日相关性' 之间的25日相关性 `ts_corr(ts_min(open, 20), ts_corr(turnover_ratio, vol, 10), 25)` 相乘。这引入了开盘价最小值作为潜在支撑位或入场情绪的衡量，并嵌套了换手率与成交量的相关性来衡量市场活跃度的内部一致性，从而捕捉价格行为与市场参与者信心的多层协同效应。

    3. 综合效应与反向排序：将优化后的“长期复合波动率比率”与“价格突破趋势与多重活跃度相关性”两部分相加，最后对结果进行排名并取负值。该因子倾向于识别那些在修正后的长期复合波动性相对较小，且价格突破趋势与市场活跃度（经过多重相关性衡量）呈现积极协同的股票。

    应用场景：
    1. 极稳健趋势捕捉：寻找在长周期波动中表现出稳定性和特定价格突破模式，并伴有活跃度协同的股票，可用于捕捉长期趋势的起点或反弹。
    2. 价值与成长型动量结合：通过复杂的价格、成交量及活跃度指标的嵌套，识别兼具价值底部支撑和成长动能初期信号的股票。
    3. 深度市场信心洞察：该因子可用于评估市场参与者对股票未来走势的深层信心，以及当前价格结构中蕴含的多维度市场活跃度变化，辅助判断市场情绪和潜在的结构性转折点。
    """

    # 1. 长期复合波动率比率
    # 1.1. 计算 adv(vol, 30)
    adv_vol_30 = adv(data['vol'], d=30)
    # 1.2. 计算 log(adv(vol, 30))
    log_adv_vol_30 = log(adv_vol_30)
    # 1.3. 计算 multiply(returns, log(adv(vol, 30)))
    returns_vol_log = multiply(data['returns'], log_adv_vol_30)
    # 1.4. 计算 ts_std_dev(multiply(returns, log(adv(vol, 30))), 25)
    numerator_volatility = ts_std_dev(returns_vol_log, d=25)

    # 1.5. 计算 subtract(high, low)
    high_minus_low = subtract(data['high'], data['low'])
    # 1.6. 计算 ts_std_dev(subtract(high, low), 25)
    denominator_volatility = ts_std_dev(high_minus_low, d=25)

    # 1.7. 计算 divide(numerator_volatility, denominator_volatility)
    # 避免除以零或非常小的数
    denominator_volatility_safe = denominator_volatility.replace(0, np.nan).fillna(1e-6)
    long_term_composite_vol_ratio = divide(numerator_volatility, denominator_volatility_safe)

    # 2. 价格突破趋势与多重活跃度相关性
    # 2.1. 计算 divide(close, pre_close)
    close_pre_close_ratio = divide(data['close'], data['pre_close'])
    # 2.2. 计算 ts_delta(divide(close, pre_close), 15)
    price_breakthrough_trend = ts_delta(close_pre_close_ratio, d=15)

    # 2.3. 计算 ts_min(open, 20)
    min_open_20 = ts_min(data['open'], d=20)

    # 2.4. 计算 ts_corr(turnover_ratio, vol, 10)
    turnover_vol_corr = ts_corr(data['turnover_ratio'], data['vol'], d=10)

    # 2.5. 计算 ts_corr(ts_min(open, 20), ts_corr(turnover_ratio, vol, 10), 25)
    nested_corr = ts_corr(min_open_20, turnover_vol_corr, d=25)

    # 2.6. 计算 multiply(price_breakthrough_trend, nested_corr)
    price_active_correlation = multiply(price_breakthrough_trend, nested_corr)

    # 3. 综合效应与反向排序
    # 3.1. 计算 add(long_term_composite_vol_ratio, price_active_correlation)
    combined_expression = add(long_term_composite_vol_ratio, price_active_correlation)

    # 3.2. 计算 -1 * rank(...)
    factor = multiply(-1, combined_expression.rank(pct=True))

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()