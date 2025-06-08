import inspect
import os
import sys
import numpy as np
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)
from operators import ts_rank, ts_decay_linear, ts_corr, indneutralize, multiply, add, divide, ts_sum, adv

def factor_0155(data, **kwargs):
    """
    数学表达式: (-1 * ts_rank(ts_decay_linear(ts_corr(indneutralize(daily_hlc_avg_weighted, IndClass.sector), ts_sum(adv60, 10.0), 10.0), 15.0), 7.0))
    中文描述: 该创新因子旨在捕捉股票价格趋势与其行业中相对成交活跃度之间的动态关系，并结合动量反转和衰减特性。首先，它计算每日最高价、最低价和收盘价的加权平均值，作为股票的日内价格中心，然后对该价格中心进行行业中性化处理，以隔离行业层面的影响，突出个股的相对表现。接着，计算该行业中性化价格中心与过去10天成交额滚动和在10天窗口下的相关性，该相关性反映了股价趋势与成交活跃度的匹配度。然后，对这个相关性序列进行15天的线性衰减处理，赋予近期数据更高的权重，捕捉市场情绪和资金流向的最新变化。最后，计算衰减后的相关性序列在过去7天内的排名，并取其负值。因子值越低，表示股票的行业中性化价格趋势与成交活跃度之间的相关性越弱或负相关性越强，并且这种弱相关性是近期形成的。这可能反映了市场对该股票的关注度下降，或者存在价格异常波动的机会，预示着潜在的动量反转。应用场景：1. **动量反转策略**: 识别那些近期价格趋势与成交量关联度较低的股票，预期它们在未来可能出现价格回归或反转。2. **风险管理**: 辅助识别市场关注度低、流动性可能不佳、价格走势脱离行业平均的股票，以规避潜在风险。3. **辅助选股**: 作为多因子模型的一部分，筛选出具有独立上涨潜力或被市场低估的股票。
    """
    # 1. 计算 daily_hlc_avg_weighted: (high + low + close) / 3
    # 这里简化为简单平均，如果需要可调整权重
    daily_hlc_avg = divide(add(add(data['high'], data['low']), data['close']), 3.0)

    # 2. 计算 indneutralize(daily_hlc_avg, IndClass.sector)
    # 假设 data['industry'] 包含了行业分类信息，对应 IndClass.sector
    data_indneutralize_hlc_avg_sector = indneutralize(daily_hlc_avg, data['industry'])

    # 3. 计算 adv60 (60日平均成交额)
    adv60_daily = adv(data['vol'], d=60)
    
    # 4. 计算 ts_sum(adv60, 10.0)
    ts_sum_adv60 = ts_sum(adv60_daily, d=10.0)

    # 5. 计算 ts_corr(indneutralize(daily_hlc_avg_weighted, IndClass.sector), ts_sum(adv60, 10.0), 10.0)
    data_ts_corr = ts_corr(data_indneutralize_hlc_avg_sector, ts_sum_adv60, d=10.0)

    # 6. 计算 ts_decay_linear(ts_corr(...), 15.0)
    data_ts_decay_linear = ts_decay_linear(data_ts_corr, d=15.0)

    # 7. 计算 ts_rank(ts_decay_linear(...), 7.0)
    data_ts_rank = ts_rank(data_ts_decay_linear, d=7.0)

    # 8. 计算 -1 * ts_rank(...)
    factor = multiply(-1, data_ts_rank)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()
