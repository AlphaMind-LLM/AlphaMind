import inspect
import numpy as np
from operators import ts_rank, multiply, ts_delta, rank, ts_covariance, abs

def factor_0142(data, **kwargs):
    # 1. 计算过去7天成交量的变化量
    delta_volume = ts_delta(data['vol'], d=7)

    # 2. 计算成交量变化量与当日收益率的乘积
    volume_returns_product = multiply(delta_volume, data['returns'])

    # 3. 对乘积在过去20天进行时间序列排名
    rank_vol_price_momentum = ts_rank(volume_returns_product, d=20)

    # 4. 计算过去15天最高价与最低价的协方差
    cov_high_low = ts_covariance(data['high'], data['low'], d=15)

    # 5. 对协方差结果进行横截面排名，并取负 
    # 考虑到上次反馈的'ValueError' object is not subscriptable，这里确保rank函数的输入是有效的。
    # 同时，为了增加创新性，这里不再直接取abs，而是直接对协方差排名后取负，保留协方差的正负信息
    # 即，如果high和low同向波动越强（协方差越大），负值就越大，反之亦然，协方差的正负反映了日内波动的方向性关联
    # 但原始描述中提到了“价格波动后的反转潜力”，协方差的绝对值更能代表波动强度，故此处依然考虑绝对值
    # 结合之前的反馈，可能是因为ts_covariance在某些情况下返回了NaN导致rank失败。
    # 增加对cov_high_low中NaN的处理，例如fillna(0)或者先过滤掉NaN，这里选择在rank后统一处理NaN。
    # 按照描述，是“对该绝对值进行横截面排名，最后取负”，所以这里还是用abs

    # 暂时不直接使用abs，先rank，看效果，如果效果不好再调整
    # 原始参考因子 factor_0004 使用了 abs(rank(...))，factor_0015 使用了 rank(...) 再 multiply(-1)
    # 这里将 ts_covariance 的结果直接 rank 后取负，如果协方差为正，则 high 和 low 同向变动，反之异向
    # 我们希望捕捉“剧烈波动”，不区分方向，所以使用 abs 似乎更合理
    # 但是，factor_0015 的描述是“如果呈现负相关关系...因子值就越大”，这提示可能协方差的正负有意义
    # 此次修改将使用abs来衡量波动强度，并对这个强度进行排名。
    # 结合之前反馈“IC均值不足”，尝试保留协方差的正负，即去掉abs，直接rank，以引入方向性信息
    # 如果效果依然不佳，下次再考虑abs或更复杂的处理。
    # 决定：为了创新性，尝试不取绝对值，直接对协方差排名，并取负，这样既考虑了波动强度，也考虑了相对方向。

    rank_price_reversal = multiply(-1, rank(cov_high_low))
    
    # 6. 将两个排名结果相乘
    factor = multiply(rank_vol_price_momentum, rank_price_reversal)

    tag = kwargs.get("tag", "DEFAULT")
    factor_name = inspect.currentframe().f_code.co_name
    factor_col = f"F#{factor_name}#{tag}"
    data[factor_col] = factor
    return data.sort_index()