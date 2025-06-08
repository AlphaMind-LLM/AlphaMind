import inspect
import numpy as np
from operators import add, ts_delta, ts_decay_linear, ts_rank, ts_corr, rank, adv, ts_std_dev, divide

def factor_0122(data, **kwargs):
    # 分子部分：多维动量与量价协同
    # 1.1 综合价格趋势动量：ts_rank(ts_decay_linear(ts_delta(add(vwap, close, high), 3.5), 7.2), 6.7)
    add_vwap_close_high = add(data['vwap'], data['close'], data['high'])
    ts_delta_add_prices = ts_delta(add_vwap_close_high, 3.5)
    ts_decay_linear_delta_prices = ts_decay_linear(ts_delta_add_prices, 7.2)
    momentum_rank = ts_rank(ts_decay_linear_delta_prices, 6.7)

    # 1.2 最低价与成交额相关性排名：ts_rank(ts_corr(rank(low), rank(adv(vol, 20)), 5.0), 8.0)
    rank_low = rank(data['low'])
    adv_vol_20 = adv(data['vol'], 20)
    rank_adv_vol_20 = rank(adv_vol_20)
    corr_low_adv_vol = ts_corr(rank_low, rank_adv_vol_20, 5.0)
    corr_rank = ts_rank(corr_low_adv_vol, 8.0)

    # 1.3 分子计算：两者之差
    numerator = momentum_rank - corr_rank

    # 分母部分：波动与交易效率修正
    # 2.1 收益率标准差：ts_std_dev(returns, 10)
    returns_std_dev = ts_std_dev(data['returns'], 10)

    # 2.2 VWAP/Close比值线性衰减排名：rank(ts_decay_linear(divide(vwap, close), 5.0))
    vwap_div_close = divide(data['vwap'], data['close'])
    decay_linear_vwap_close = ts_decay_linear(vwap_div_close, 5.0)
    rank_decay_linear_vwap_close = rank(decay_linear_vwap_close)

    # 2.3 20日平均成交额排名：rank(adv(vol, 20)) (已在1.2计算 adv_vol_20)
    # rank_adv_vol_20_denom = rank(adv_vol_20) # 再次调用rank，确保分母计算独立

    # 2.4 价格效率与流动性比率
    # 避免除以零或非常小的数，对rank_adv_vol_20_denom进行处理，例如加一个小数或限制最小值
    # 这里直接使用rank_adv_vol_20，如果它的值包含0或接近0，可能需要额外处理
    efficiency_liquidity_ratio = divide(rank_decay_linear_vwap_close, rank_adv_vol_20 + 1e-6) # 加上一个很小的值避免分母为0

    # 2.5 分母计算
    denominator = returns_std_dev * efficiency_liquidity_ratio

    # 避免分母为0或NaN，将其替换为NaN，或者用一个小的非零值
    denominator = denominator.replace([np.inf, -np.inf], np.nan).fillna(1e-6)

    # 最终因子计算
    factor = divide(numerator, denominator)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data
