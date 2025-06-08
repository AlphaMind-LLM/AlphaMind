import inspect
import numpy as np
from operators import rank, ts_sum, ts_decay_linear, abs, ts_delta, ts_corr, ts_rank, multiply, add

def factor_0323(data, **kwargs):
    """
    数学表达式: (-1 * (ts_rank(ts_decay_linear(ts_corr(rank(ts_sum(close, 7)), ts_decay_linear(abs(ts_delta(volume, 7)), 10.0), 12.0), 20.0), 8.0))) / add(1, ts_rank(ts_corr(vwap, high, 7), 15))
    中文描述: 该创新因子旨在深度挖掘价格动量与成交量异常变化之间的协同和背离关系，并引入高价（high）作为参考来增强信号的稳定性及有效性。核心逻辑是：1. 价格动量衡量：计算过去7日收盘价总和的排序（rank(ts_sum(close, 7))），以捕捉短期价格积累的趋势强度。2. 成交量异常动量：计算过去7日成交量绝对变化的线性衰减（ts_decay_linear(abs(ts_delta(volume, 7)), 10.0)），旨在捕捉成交量剧烈波动且近期更重要的信息。3. 动量协同/背离：计算前两项指标在过去12天内的相关性（ts_corr(..., 12.0)），度量价格趋势与成交量异常之间的同步性。4. 时间平滑与排名：对上述相关性进行20天的线性衰减处理（ts_decay_linear(..., 20.0)），赋予近期数据更大权重，并计算其在过去8天内的排名（ts_rank(..., 8.0)）。5. 辅助验证与增强：引入VWAP与历史最高价（high）在过去7天内的相关性（ts_corr(vwap, high, 7)），并计算其15日排名（ts_rank(..., 15)）作为分母。VWAP与High的相关性可以反映市场平均成交成本与日内强势表现的一致性。最后，将核心动量因子取负值并除以 (1 + VWAP与High相关性排名)。取负值旨在识别动量协同性较弱或趋势与成交量出现背离的股票，而分母部分的引入，则使得因子更加关注价格成交成本与历史高点强弱不匹配的潜在反转机会。该因子旨在识别那些趋势的可持续性存疑或伴随异常交易行为（如放量滞涨、缩量上涨等）的股票，可能预示着短期趋势的反转或修正，优化了上一次IC偏低的问题。
    """

    # Factor_0044启发: 利用rank和ts_corr结合多时间窗口的数据
    # Factor_0296启发: 利用ts_rank和ts_decay_linear以及-1反向操作
    # Factor_0315启发: 价格动量与成交量活跃度背离的思路
    # Factor_0141启发: 结合rank(vwap)和成交量，以及abs(ts_delta(close, 2))的思路

    # 价格动量项
    price_sum_7 = ts_sum(data['close'], 7)
    rank_price_sum_7 = rank(price_sum_7)

    # 成交量异常动量项
    volume_delta_7 = ts_delta(data['vol'], 7)
    abs_volume_delta_7 = abs(volume_delta_7)
    decayed_abs_volume_delta_7 = ts_decay_linear(abs_volume_delta_7, 10.0)

    # 价格动量与成交量异常动量的相关性，并进行衰减和排名
    corr_price_vol = ts_corr(rank_price_sum_7, decayed_abs_volume_delta_7, 12.0)
    decayed_corr_price_vol = ts_decay_linear(corr_price_vol, 20.0)
    ranked_decayed_corr_price_vol = ts_rank(decayed_corr_price_vol, 8.0)

    # 分子部分：取负，旨在识别动量协同性较弱或趋势与成交量出现背离的股票
    numerator = multiply(-1, ranked_decayed_corr_price_vol)

    # VWAP与High的相关性作为分母辅助验证项（参考Factor_0296和Factor_0141中VWAP的使用）
    corr_vwap_high = ts_corr(data['vwap'], data['high'], 7)
    ranked_corr_vwap_high = ts_rank(corr_vwap_high, 15)
    
    # 分母部分：加1防止除以零，并使分母始终为正
    denominator = add(1, ranked_corr_vwap_high)

    # 最终因子
    factor = numerator / denominator.replace(0, np.nan).fillna(1e-6) # 避免除以零

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()