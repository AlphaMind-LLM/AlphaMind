import inspect
import os
import sys
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import ts_rank, ts_decay_linear, ts_corr, ts_delta, multiply, ts_scale, ts_sum, subtract, divide, add

def factor_0428(data, **kwargs):
    """
    数学表达式: (-1 * ts_rank(ts_decay_linear(ts_corr(vwap, ts_delta(close, 5), 10), 10), 7)) + (ts_scale(((ts_sum(close, 5) / 5) - close)))
    中文描述: 该创新因子结合了量价关系、短期动量和均值回归的概念。首先，它计算成交量加权平均价（VWAP）与5日收盘价变化（短期动量）在过去10天的相关性，捕获短期内价格变动与交易强度的同步性；然后对这个相关性进行10天的线性衰减处理，赋予近期数据更大权重；最后对衰减后的相关性值计算其在过去7天内的排名并取负值。这一部分旨在识别量价背离或短期动量持续性差的股票。在此基础上，因子进一步加入了过去5天收盘价均值与当天收盘价的差值（短期均值回归信号）并进行标准化。负值排名和均值回归的叠加，使得该因子能够捕捉那些短期内量价关系不稳定、动能衰减，且价格偏离短期均值的股票，这些股票可能面临反转机会。
    应用场景：
    1. 反转策略：识别潜在的价值回归或价格修正机会，当因子值较低（负值越大）时，可能预示着短期内量价关系不稳定且有均值回归的潜力，适合构建反转策略的多头或空头组合。
    2. 风险管理：警示短期动量与基本面脱节的风险，帮助投资者规避潜在的价格波动风险。
    3. 市场情绪分析：辅助分析市场情绪，识别市场关注度变化较大的标的，作为辅助判断指标。
    """
    # 参考因子 factor_0296.py 和 factor_0031.py 进行融合和创新

    # 第一部分：参考 factor_0296.py 的变体，捕捉量价关系和动量反转信号
    # 1. 计算 ts_delta(close, 5) - 缩短周期，更关注短期动量
    close_delta_5 = ts_delta(data['close'], 5)
    
    # 2. 计算 ts_corr(vwap, ts_delta(close, 5), 10) - 缩短相关性窗口，捕捉更近期的量价关系
    vwap_momentum_corr = ts_corr(data['vwap'], close_delta_5, 10)
    
    # 3. 计算 ts_decay_linear(ts_corr(...), 10.0) - 保持线性衰减，赋予近期数据更大权重
    decayed_corr = ts_decay_linear(vwap_momentum_corr, 10.0)
    
    # 4. 计算 ts_rank(decayed_corr, 7.0) - 保持排名和负号，识别反转潜力
    ranked_decayed_corr = ts_rank(decayed_corr, 7.0)
    
    # 5. 计算 -1 * ts_rank(...)，负号表示低排名（即量价关系更差或不稳定）的股票具有更高因子值（反转潜力）
    part1_factor = multiply(-1, ranked_decayed_corr)

    # 第二部分：参考 factor_0031.py 的第一部分，捕捉短期均值回归信号
    # 1. 计算 ts_sum(close, 5) - 使用更短期的均值，强调短期均值回归
    ts_sum_close_5 = ts_sum(data['close'], 5)
    
    # 2. 计算 (ts_sum(close, 5) / 5)
    avg_close_5 = divide(ts_sum_close_5, 5)
    
    # 3. 计算 ((ts_sum(close, 5) / 5) - close) - 短期均值与当前收盘价的差值
    diff_avg_close = subtract(avg_close_5, data['close'])
    
    # 4. 计算 ts_scale(((ts_sum(close, 5) / 5) - close)) - 标准化以消除量纲影响
    part2_factor = ts_scale(diff_avg_close)

    # 组合两部分：将量价反转信号与短期均值回归信号相加
    # 结合因子0296的量价关系不稳定指示和因子0031的均值回归指示
    factor = add(part1_factor, part2_factor)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()