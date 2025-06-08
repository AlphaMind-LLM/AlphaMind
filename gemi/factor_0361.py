import inspect
import numpy as np
import pandas as pd
from operators import rank, ts_corr, ts_delta, ts_decay_linear, ts_rank, adv, ts_std_dev, ts_scale, add, subtract, sign, abs, log

def factor_0361(data, **kwargs):
    """
    数学表达式: (rank(ts_decay_linear(ts_corr(rank(ts_delta(vwap, 3)), rank(adv(vol, 60)), 15), 30)) - rank(ts_delta(add(close, open), 5))) * ts_scale(ts_std_dev(returns, 20), 8) + sign(ts_rank(ts_corr(rank(open), rank(vol), 10), 10)) * rank(abs(ts_delta(close, 1)))
    中文描述: 该因子旨在捕捉市场中的复杂反转机会，融合了VWAP变化与流动性的协同效应、短期价格动量、市场波动率以及盘中量价行为。前一部分（主成分）通过计算短期VWAP变化率的排名与长期平均成交量的排名之间的相关性，并进行线性衰减和时间序列排名，旨在识别VWAP和成交量协同变化下的潜在反转点。这部分的思想来源于对factor_0202和factor_0195的借鉴，但将VWAP的最大值调整为变化率，以更敏感地捕捉短期趋势的转折，并与长期流动性进行关联。主成分中减去了收盘价与开盘价之和的短期变化排名，以识别两种趋势的背离，当VWAP和流动性指示反转，而开盘-收盘趋势仍在延续时，这种背离强化了反转信号。主成分乘以归一化的日收益率标准差，使得因子在市场波动剧烈时具有更高的权重，以适应不同的市场环境。后一部分（修正项）则创新性地引入了开盘价和成交量的相关性排名的时间序列排名，通过其符号来调整因子，以捕捉盘中交易情绪对反转信号的影响；并结合了收盘价绝对变化量的排名，进一步量化日内价格波动强度。当开盘价与成交量显示一致的趋势（比如都处在高位或低位），且收盘价有剧烈波动时，修正项会增强或削弱主成分的反转信号。应用场景包括：1. 短期反转策略：在因子值极端时寻找买卖点；2. 风险管理：识别市场情绪的极端偏离；3. 结合其他策略：作为择时或选股的辅助因子。
    """

    # 主成分 (A-B) * C
    # A部分：VWAP变化与流动性的协同效应
    # 1. 计算 ts_delta(vwap, 3) - 短期VWAP的变化率
    delta_vwap = ts_delta(data['vwap'], d=3)
    # 2. 对短期VWAP变化率进行排名
    rank_delta_vwap = rank(delta_vwap)

    # 3. 计算 adv(vol, 60) - 长期平均成交量
    adv_60 = adv(data['vol'], d=60)
    # 4. 对长期平均成交量进行排名
    rank_adv_60 = rank(adv_60)

    # 5. 计算 ts_corr(rank_delta_vwap, rank_adv_60, 15) - 短期VWAP变化排名与长期成交量排名相关性
    corr_vwap_vol = ts_corr(rank_delta_vwap, rank_adv_60, d=15)

    # 6. 计算 ts_decay_linear(corr_vwap_vol, 30) - 衰减相关性
    decay_corr = ts_decay_linear(corr_vwap_vol, d=30)
    # 7. 计算 rank(decay_corr) - 对衰减后的相关性进行排名
    term_A = rank(decay_corr)

    # B部分：短期价格动量
    # 8. 计算 add(close, open) - 收盘价与开盘价之和
    close_plus_open = add(data['close'], data['open'])
    # 9. 计算 ts_delta(close_plus_open, 5) - 短期(close+open)的变化量
    delta_price_sum = ts_delta(close_plus_open, d=5)
    # 10. 对变化量进行排名
    term_B_rank_delta = rank(delta_price_sum)

    # C部分：市场波动率调整
    # 11. 计算 ts_std_dev(returns, 20) - 过去20天收益率的标准差
    std_dev_returns = ts_std_dev(data['returns'], d=20)
    # 12. 计算 ts_scale(std_dev_returns, 8) - 标准化波动率
    scaled_volatility = ts_scale(std_dev_returns, d=8)

    # 主成分组合
    main_component = subtract(term_A, term_B_rank_delta).multiply(scaled_volatility)

    # 修正项：盘中量价行为
    # 13. 计算 rank(open) 和 rank(vol)
    rank_open = rank(data['open'])
    rank_vol = rank(data['vol'])

    # 14. 计算 ts_corr(rank(open), rank(vol), 10) - 开盘价排名与成交量排名相关性
    corr_open_vol = ts_corr(rank_open, rank_vol, d=10)
    # 15. 计算 ts_rank(corr_open_vol, 10) - 对相关性进行时间序列排名
    ts_rank_corr_open_vol = ts_rank(corr_open_vol, d=10)

    # 16. 计算 sign(ts_rank_corr_open_vol) - 获取符号
    sign_corr_factor = sign(ts_rank_corr_open_vol)

    # 17. 计算 abs(ts_delta(close, 1)) - 收盘价绝对变化量
    abs_delta_close = abs(ts_delta(data['close'], d=1))
    # 18. 计算 rank(abs_delta_close) - 对绝对变化量进行排名
    rank_abs_delta_close = rank(abs_delta_close)

    # 修正项组合
    correction_term = sign_corr_factor.multiply(rank_abs_delta_close)

    # 最终因子 (Main Component + Correction Term)
    factor = add(main_component, correction_term)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()