import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import ts_rank, ts_decay_linear, ts_corr, rank, ts_delta, ts_std_dev, subtract, add, multiply

def factor_0165(data, **kwargs):
    """
    数学表达式: (-1 * ts_rank(ts_decay_linear(ts_corr(rank(ts_delta(vwap, 3)), rank(returns), 5), 8), 10) + rank((1 - rank(ts_std_dev(returns, 3)) + (1 - rank(ts_delta(close, 2))))) )
    中文描述: 本因子旨在捕捉市场中由成交量加权平均价变化趋势、收益率波动和短期动量反转共同驱动的股票特性。它结合了多个参考因子的核心思想，并引入新的组合逻辑和参数：

    1. VWAP趋势与收益率波动的相关性：首先，计算VWAP在过去3个交易日的涨跌幅度，并对其进行排名，反映VWap的短期动量强度。同时，计算日收益率的排名。然后，计算这两个排名在过去5天内的相关性，这个相关性可以看作是价格趋势与市场情绪（通过回报衡量）之间的协同效应。通过对VWAP短期变化进行排名，而非直接使用其数值，可以减少极端值的影响，更关注其在所有股票中的相对位置。对returns进行排名而不是直接使用，是为了标准化不同股票的回报“强度”。
    2. 线性衰减与时间序列排名： 对上述相关性应用8天的线性衰减，使得近期的相关性对因子值的影响更大。接着，对衰减后的值进行10天的时序排名，进一步强调近期表现优异或劣异的相关性模式。
    3. 波动率与短期动量反转： 这个部分借鉴了factor_0033的思路，用于衡量收益率波动率和短期价格动量。具体为：1减去过去3天收益率标准差的排名（捕捉低波动率的股票倾向），加上1减去收盘价2日变化的排名（捕捉短期价格下跌后的反转潜力）。
    4. 负号与综合影响： 第一部分的结果乘以-1，使得负号的ts_rank值越大，表示VWAP趋势与收益排名的相关性越强，可能预示着趋势的延续或反转。最后，将第一部分（关于VWAP和收益率相关性）的结果与第二部分（关于波动率和短期动量反转）进行加权求和，然后对整体结果再进行一次排名。这样做是为了综合考量价格趋势、收益率波动和市场反转倾向。

    应用场景：
    1. 动量反转混合策略：因子值较低的股票可能同时具备VWAP趋势与收益率相关性较弱（可能更健康或未被过度关注），以及相对较低的波动率和短期价格反转潜力。这些特性可能预示着股票未来表现稳健或存在反弹机会。
    2. 异常行为识别：因子值较高或较低的股票可能存在异常的市场行为，例如VWAP趋势与收益率高度相关且具有高波动或持续下跌动量，可用于风险预警。
    3. 多因子模型构建：作为一个新兴的、结合多维度信息的因子，可作为多因子模型中的重要组成部分，提升预测能力。

    参数说明：
    - ts_delta(vwap, 3): VWAP在过去3天的变化。
    - ts_corr(rank(ts_delta(vwap, 3)), rank(returns), 5): VWAP变化排名与收益率排名在过去5天的相关性。
    - ts_decay_linear(..., 8): 对相关性进行8天线性衰减。
    - ts_rank(..., 10): 对衰减后的相关性进行10天时序排名。
    - ts_std_dev(returns, 3): 过去3天收益率的标准差。
    - ts_delta(close, 2): 收盘价在过去2天的变化。
    - rank(...): 对内部表达式进行截面排名，并用1减去，以反转排名。最终的Rank是为了再进行一次截面比较。
    """
    # 部分1: VWAP趋势与收益率波动的相关性分析
    # 计算VWAP在过去3个交易日的涨跌幅度
    vwap_delta = ts_delta(data['vwap'], 3)
    # 对VWAP变化进行排名
    rank_vwap_delta = rank(vwap_delta, rate=2)
    # 对收益率进行排名
    rank_returns = rank(data['returns'], rate=2)
    # 计算VWAP变化排名与收益率排名在过去5天的相关性
    corr_vwap_returns = ts_corr(rank_vwap_delta, rank_returns, 5)
    # 对相关性应用8天的线性衰减
    decayed_corr = ts_decay_linear(corr_vwap_returns, 8)
    # 对衰减后的相关性进行10天的时序排名，并乘以-1
    part1 = multiply(-1, ts_rank(decayed_corr, 10))

    # 部分2: 波动率与短期动量反转分析 (借鉴 factor_0033)
    # 计算过去3天收益率的标准差
    std_dev_returns = ts_std_dev(data['returns'], 3)
    # 对标准差进行排名，并用1减去 (低波动率倾向)
    rank_std_dev_returns = rank(std_dev_returns, rate=2)
    sub_std_dev = subtract(1, rank_std_dev_returns)
    
    # 计算收盘价过去2天的变化
    delta_close = ts_delta(data['close'], 2)
    # 对收盘价变化进行排名，并用1减去 (短期下跌反转潜力)
    rank_delta_close = rank(delta_close, rate=2)
    sub_delta_close = subtract(1, rank_delta_close)
    
    # 将两部分相加
    add_parts = add(sub_std_dev, sub_delta_close)
    # 对总和进行最终排名
    part2 = rank(add_parts, rate=2)

    # 综合两个部分
    factor = add(part1, part2)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()