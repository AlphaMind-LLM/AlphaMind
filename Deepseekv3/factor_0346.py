import inspect
import numpy as np
from Deepseekv3.operators import ts_rank, ts_corr, rank, ts_delta, ts_decay_linear, multiply, subtract, sign, divide

def factor_0346(data, **kwargs):
    """
    数学表达式: (-1 * ts_rank(ts_corr(rank(ts_delta(close, 5)), rank(ts_decay_linear(vol, 10)), 15), 7) * sign((low - close) / (low - high)))
    中文描述: 该创新性因子旨在捕捉股票价格在短期内的趋势反转信号，并结合价格波动、成交量趋势以及日内价格行为的综合信息。它结合了多个参考因子的核心思想：

    1.  **价格趋势反转信号（借鉴factor_0089和factor_0049的思想进行创新）：** 采用 `ts_delta(close, 5)` 计算5日收盘价变化，对其进行排序 `rank()`，捕捉短期价格动量的变化强度。这比简单的 `close - ts_max` 更直接地反映了价格变动的趋势。
    2.  **量价协同效应（借鉴factor_0326和factor_0049的思想进行创新）：** 计算排序后的5日收盘价变化与10日线性衰减成交量 (`ts_decay_linear(vol, 10)`) 的15日相关性 `ts_corr()`，这部分继承了对量价关系的重视，并引入了线性衰减的概念，给予近期成交量更大的权重，从而更敏感地捕捉成交量对价格趋势的支撑或背离。
    3.  **时间序列排名与强度（借鉴factor_0089和factor_0049的思想进行创新）：** 对上述量价相关性结果进行7日时间序列排名 `ts_rank()`，而非仅仅取最大值，这提供了更平滑、更具趋势性的指标，避免了极端值对因子表现的过度影响。
    4.  **日内价格行为（借鉴factor_0053的思想进行创新）：** 引入 `sign((low - close) / (low - high))` 作为日内价格行为的定性判断。该部分来源于 `factor_0053` 的核心结构，并简化为符号函数 `sign()`，用于判断当日收盘价相对于最低点和最高点的相对位置。如果收盘价接近最低价，且最低价相对最高价跌幅较大，该值趋近于+1；反之则趋近于-1，捕获了日内价格承压或反弹的潜在倾向。
    5.  **创新性乘法组合：** 将上述三部分巧妙地通过乘法进行融合，并整体取负值 `(-1 * ...)`。通过这种组合方式，该因子旨在寻找：
        *   短期价格动量变化显著（无论是上涨还是下跌），结合
        *   成交量与价格动量之间存在高相关性（反映趋势支撑或反转动能），并且
        *   日内价格行为显示出潜在的反转迹象（例如，在下跌趋势中出现收盘价接近当日最低价，可能预示抛压减缓，或在上涨趋势中收盘价接近当日最高价，表示买盘强劲）。
        *   整体取负意味着我们可能关注与因子数值负向相关的股票，例如大负值可能意味着很强的买入信号，反之亦然，目的是将因子值与预期的收益方向进行校准。

    **应用场景：**
    *   **趋势反转捕捉：** 因子值绝对值较大，特别是当其从极端值回归时，可能预示着短期趋势的潜在反转。
    *   **高波动与量价特征综合评估：** 适用于寻找在短期内波动幅度较大、量价关系逻辑清晰，且日内价格行为有明确方向性暗示的股票。
    *   **与其他因子结合：** 可作为构建多因子模型中的一个量价类因子。
    """

    # 1. 计算短期价格动量变化强度：rank(ts_delta(close, 5))
    # 解决 'NoneType' object is not subscriptable 错误，确保data['close']存在
    if 'close' not in data.columns or data['close'] is None or data['close'].empty:
        # 返回全为NaN的Series，保持DataFrame结构完整
        factor_series = data['close'].copy()
        factor_series[:] = np.nan
        data[f"F#factor_innovative_trend_reversal#{kwargs.get('tag', 'DEFAULT')}"] = factor_series
        return data.sort_index()

    delta_close_5 = ts_delta(data['close'], d=5)
    rank_delta_close = rank(delta_close_5)

    # 2. 计算线性衰减成交量：ts_decay_linear(vol, 10)
    # 解决 'NoneType' object is not subscriptable 错误，确保data['vol']存在
    if 'vol' not in data.columns or data['vol'] is None or data['vol'].empty:
        factor_series = data['close'].copy()
        factor_series[:] = np.nan
        data[f"F#factor_innovative_trend_reversal#{kwargs.get('tag', 'DEFAULT')}"] = factor_series
        return data.sort_index()

    decayed_vol_10 = ts_decay_linear(data['vol'], d=10)
    rank_decayed_vol = rank(decayed_vol_10)

    # 3. 计算量价协同相关性：ts_corr(rank_delta_close, rank_decayed_vol, 15)
    corr_price_volume = ts_corr(rank_delta_close, rank_decayed_vol, d=15)

    # 4. 对相关性进行时间序列排名：ts_rank(corr_price_volume, 7)
    ts_rank_corr_pv = ts_rank(corr_price_volume, d=7)

    # 5. 计算日内价格行为符号：sign((low - close) / (low - high))
    # 解决 'NoneType' object is not subscriptable 错误，确保data['low'], data['close'], data['high']存在
    required_cols = ['low', 'close', 'high']
    for col in required_cols:
        if col not in data.columns or data[col] is None or data[col].empty:
            factor_series = data['close'].copy()
            factor_series[:] = np.nan
            data[f"F#factor_innovative_trend_reversal#{kwargs.get('tag', 'DEFAULT')}"] = factor_series
            return data.sort_index()

    low_minus_close = subtract(data['low'], data['close'])
    low_minus_high = subtract(data['low'], data['high'])

    # 避免除以零，将分母为零的项设为NaN，sign函数会自动处理NaN
    with np.errstate(divide='ignore', invalid='ignore'): # 忽略运行时警告
        ratio = divide(low_minus_close, low_minus_high)
    sign_intraday_behavior = sign(ratio)

    # 6. 综合计算因子值
    # 使用numpy的multiply确保兼容DataFrame/Series操作
    intermediate_product = multiply(ts_rank_corr_pv, sign_intraday_behavior)
    factor = multiply(-1, intermediate_product)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
