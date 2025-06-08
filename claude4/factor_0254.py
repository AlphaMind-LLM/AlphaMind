import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import rank, ts_decay_linear, ts_delta, ts_rank, subtract, multiply, add, divide, ts_corr, adv, ts_sum

def factor_0254(data, **kwargs):
    """
    数学表达式: ((rank(ts_decay_linear(vwap_change_momentum, 7)) - ts_rank(ts_decay_linear(price_deviation_vol_rank, 11), 7)) * ts_corr(rank(ts_delta(low, 3)), rank(adv(vol, 60)), 15) * -1)
    中文描述: 该因子结合了短期VWAP动量、价格偏离成交量排名以及基于低点排名和长期平均成交额排名的相关性。它旨在捕捉市场中短期动量的衰减，同时融入量价关系进行验证。
    
    具体计算过程：
    1. VWAP变化动量：计算VWAP的短期变化率 (类似 factor_0065 中的 ts_delta(vwap, 3.51013))，并对其进行线性衰减处理和排名。
    2. 价格偏离成交量排名：根据 (low - open) 相对于当日波动范围 (high - low) 的比例，结合成交量的影响，量化价格偏离程度，然后对结果进行排名并线性衰减。
    3. 量价相关性（修正）：计算过去一定周期内最低价的排名与60日平均成交额（adv60）排名的相关性。这里引入了较长的adv周期，以捕捉更宏观的资金流向。
    4. 最终因子值：将VWAP动量排名与价格偏离成交量排名进行差异运算，再乘以修正后的量价相关性，并取负值。负值可能预示着短期超卖或反转机会，同时结合量价相关性来确认信号的可靠性。

    应用场景：
    1. 短期反转策略：因子值较低（负值越大）可能表示股票短期超卖，同时伴随合适的量价关系，预示潜在的反弹机会。
    2. 动量衰竭识别：结合VWAP动量衰减，当因子持续走低时，可能预示原有动能的减弱，为反向操作提供依据。
    3. 量价协同验证：通过引入多维度量价相关性，提高信号的置信度，减少假信号。
    4. 市场情绪度量：因子结合了价格行为、成交量和它们之间的关系，可以作为衡量市场短期情绪和潜在反转强度的指标。
    """

    # Component 1: VWAP Change Momentum
    # Referencing factor_0065 for VWAP delta and linear decay ranking
    vwap_delta_val = ts_delta(data['vwap'], 3) # Short-term vwap change (e.g., 3 days)
    vwap_decay_linear_val = ts_decay_linear(vwap_delta_val, 7) # Decay over 7 days
    vwap_change_momentum_rank = rank(vwap_decay_linear_val) # Rank the decaying momentum

    # Component 2: Price Deviation and Volume Influence Ranking
    # Adapting ideas from factor_0059 and factor_0065's price deviation logic
    # Simplified price deviation: (low - open) / (high - low) considering intraday position
    # Then multiply by volume to incorporate volume impact on deviation significance
    price_range = subtract(data['high'], data['low'])
    price_deviation_ratio = divide(subtract(data['low'], data['open']), price_range) # How far low is from open, normalized by range
    price_deviation_vol = multiply(price_deviation_ratio, data['vol'])

    price_deviation_vol_decay_linear = ts_decay_linear(price_deviation_vol, 11) # Decay over 11 days
    price_deviation_vol_rank = ts_rank(price_deviation_vol_decay_linear, 7) # ts_rank over 7 days

    # Component 3: Enhanced Volume-Price Correlation (Long-term adv and low rank correlation)
    # Referencing factor_0074, but with a longer adv lookback (60 days) to capture broader trends
    rank_low = rank(data['low'])
    data['adv60'] = adv(data['vol'], 60) # 60-day average daily volume
    rank_adv60 = rank(data['adv60'])
    volume_price_correlation = ts_corr(rank_low, rank_adv60, 15) # Correlation over 15 days

    # Combining components with innovation:
    # The idea is that divergence between decaying short-term VWAP momentum rank and price-volume deviation rank
    # amplified by a long-term volume-price correlation, and then negative to indicate potential reversal.
    intermediate_diff = subtract(vwap_change_momentum_rank, price_deviation_vol_rank)
    factor = multiply(multiply(intermediate_diff, volume_price_correlation), -1)

    # Clean up temporary columns if any were added to data
    del data['adv60']

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()