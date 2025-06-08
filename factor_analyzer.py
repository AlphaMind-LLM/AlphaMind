import gc
import importlib
import json
import multiprocessing
import os
import sys
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor

from backtest import WeightBacktest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
mp_context = 'spawn'
import pandas as pd
import numpy as np
from typing import Dict, Tuple, List, Optional, Any
import logging
from tqdm import tqdm
import time as pytime
chunksize_n=2
chunksize_m=100


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)
CODES_10 = [ "MSFT", "AAPL", "NVDA", "AMZN", "GOOGL", "GOOG", "META", "AVGO", "TSLA", "NFLX" ]
CODES_20 = [
    "AAPL", "ADBE", "AMAT", "AMD", "AMZN", "ASML", "AVGO", "CMCSA", "COST", "CSCO",
    "GOOGL", "INTU", "META", "MSFT", "NFLX", "NVDA", "PEP", "QCOM", "TMUS", "TSLA"
]
CODES_100=[
    "MSFT", "AAPL", "NVDA", "AMZN", "GOOGL", "GOOG", "META", "AVGO", "TSLA", "NFLX",
    "COST", "PLTR", "TMUS", "ASML", "CSCO", "AZN", "LIN", "ISRG", "PEP", "INTU",
    "BKNG", "ADBE", "AMD", "PDD", "QCOM", "AMGN", "TXN", "HON", "ARM", "GILD",
    "CMCSA", "VRTX", "AMAT", "PANW", "ADP", "MELI", "CRWD", "MSTR", "APP", "ADI",
    "SBUX", "LRCX", "KLAC", "MU", "INTC", "MDLZ", "DASH", "CTAS", "CDNS", "FTNT",
    "ORLY", "CEG", "ABNB", "SNPS", "MAR", "WDAY", "PYPL", "REGN", "ROP", "CHTR",
    "ADSK", "CPRT", "MNST", "AEP", "TEAM", "MRVL", "PAYX", "CSX", "AXON", "NXPI",
    "PCAR", "KDP", "FAST", "EXC", "ROST", "CCEP", "VRSK", "XEL", "FANG", "TTWO",
    "EA", "CTSH", "IDXX", "BKR", "DDOG", "ZS", "KHC", "ODFL", "LULU", "GEHC",
    "CSGP", "DXCM", "ANSS", "TTD", "MCHP", "CDW", "WBD", "GFS", "BIIB", "ON",
    "MDB"
]
INDUSTRY_MAP_10={
    # 科技 - Technology
    "MSFT": "Technology",  # 微软 - 软件/云服务
    "AAPL": "Technology",  # 苹果 - 消费电子/软件
    "AMZN": "Technology",  # 亚马逊 - 云服务/电商平台
    "GOOGL": "Technology",  # Alphabet A类股 - 互联网/搜索
    "GOOG": "Technology",  # Alphabet C类股 - 互联网/搜索
    "META": "Technology",  # Meta - 社交媒体/VR
    "NFLX": "Technology",  # Netflix - 流媒体/内容

    # 半导体 - Semiconductor
    "NVDA": "Semiconductor",  # 英伟达 - GPU/AI芯片
    "AVGO": "Semiconductor",  # 博通 - 半导体/通信芯片

    # 消费者自主品牌 - Discretionary
    "TSLA": "Discretionary"  # 特斯拉 - 电动汽车/清洁能源
}
INDUSTRY_MAP_20 = {
    # 科技
    "AAPL": "Technology",
    "ADBE": "Technology",
    "MSFT": "Technology",
    "GOOGL": "Technology",
    "META": "Technology",
    "INTU": "Technology",
    "AMZN": "Technology",  # 尽管有零售业务，但常被归类为科技

    # 半导体
    "AMAT": "Semiconductor",
    "AMD": "Semiconductor",
    "ASML": "Semiconductor",
    "AVGO": "Semiconductor",
    "NVDA": "Semiconductor",
    "QCOM": "Semiconductor",

    # 通信/媒体
    "NFLX": "Communication",
    "CMCSA": "Communication",
    "TMUS": "Communication",
    "CSCO": "Communication",

    # 消费品/零售
    "COST": "Consumer",
    "PEP": "Consumer",

    # 其他
    "TSLA": "Discretionary"  # 消费者自主品牌/汽车
}

INDUSTRY_MAP_100={
    # 科技 - Technology
    "AAPL": "Technology",
    "ADBE": "Technology",
    "MSFT": "Technology",
    "GOOGL": "Technology",
    "GOOG": "Technology",
    "META": "Technology",
    "INTU": "Technology",
    "AMZN": "Technology",
    "PANW": "Technology",
    "CDNS": "Technology",
    "SNPS": "Technology",
    "ADSK": "Technology",
    "TEAM": "Technology",
    "WDAY": "Technology",
    "CRWD": "Technology",
    "DDOG": "Technology",
    "ZS": "Technology",
    "MSTR": "Technology",
    "APP": "Technology",
    "TTD": "Technology",
    "MDB": "Technology",

    # 半导体 - Semiconductor
    "NVDA": "Semiconductor",
    "AVGO": "Semiconductor",
    "AMD": "Semiconductor",
    "QCOM": "Semiconductor",
    "TXN": "Semiconductor",
    "AMAT": "Semiconductor",
    "ASML": "Semiconductor",
    "LRCX": "Semiconductor",
    "KLAC": "Semiconductor",
    "MU": "Semiconductor",
    "INTC": "Semiconductor",
    "ADI": "Semiconductor",
    "MRVL": "Semiconductor",
    "NXPI": "Semiconductor",
    "MCHP": "Semiconductor",
    "ARM": "Semiconductor",
    "ON": "Semiconductor",
    "GFS": "Semiconductor",

    # 通信/媒体 - Communication
    "NFLX": "Communication",
    "CMCSA": "Communication",
    "TMUS": "Communication",
    "CSCO": "Communication",
    "CHTR": "Communication",
    "WBD": "Communication",
    "FTNT": "Communication",

    # 消费品/零售 - Consumer
    "COST": "Consumer",
    "PEP": "Consumer",
    "SBUX": "Consumer",
    "MDLZ": "Consumer",
    "ORLY": "Consumer",
    "MAR": "Consumer",
    "ABNB": "Consumer",
    "ROST": "Consumer",
    "MNST": "Consumer",
    "KDP": "Consumer",
    "KHC": "Consumer",
    "LULU": "Consumer",
    "CCEP": "Consumer",

    # 消费者自主品牌/汽车 - Discretionary
    "TSLA": "Discretionary",
    "BKNG": "Discretionary",
    "MELI": "Discretionary",
    "DASH": "Discretionary",
    "PDD": "Discretionary",
    "TTWO": "Discretionary",
    "EA": "Discretionary",

    # 生物医药 - Biotechnology/Healthcare
    "AMGN": "Biotechnology",
    "AZN": "Biotechnology",
    "GILD": "Biotechnology",
    "VRTX": "Biotechnology",
    "REGN": "Biotechnology",
    "BIIB": "Biotechnology",
    "ISRG": "Biotechnology",
    "DXCM": "Biotechnology",
    "IDXX": "Biotechnology",
    "GEHC": "Biotechnology",

    # 工业 - Industrial
    "HON": "Industrial",
    "ADP": "Industrial",
    "CTAS": "Industrial",
    "PAYX": "Industrial",
    "CSX": "Industrial",
    "PCAR": "Industrial",
    "FAST": "Industrial",
    "ROP": "Industrial",
    "CPRT": "Industrial",
    "AXON": "Industrial",
    "ODFL": "Industrial",
    "CDW": "Industrial",
    "CTSH": "Industrial",
    "ANSS": "Industrial",
    "BKR": "Industrial",

    # 公用事业 - Utilities
    "AEP": "Utilities",
    "EXC": "Utilities",
    "XEL": "Utilities",
    "CEG": "Utilities",

    # 化学/材料 - Materials
    "LIN": "Materials",

    # 金融服务 - Financial Services
    "PYPL": "Financial",
    "VRSK": "Financial",

    # 能源 - Energy
    "FANG": "Energy",

    # 房地产/数据服务 - Real Estate/Data
    "CSGP": "Real Estate",

    # 零售/电商 - Retail
    "PLTR": "Technology"  # 大数据分析平台，归类为科技
}


def get_stock_data(
        symbol: str,
        sdt: str = "20150101",
        edt: str = "20220101",
        data_dir: str = "C:/Users/Administrator/PycharmProjects/factor_mining/nasdaq_stocks_data_top20",
) -> pd.DataFrame:
    """
    获取股票数据

    Args:
        symbol: 股票代码，例如 'AAPL'
        sdt: 起始日期，格式为 'YYYYMMDD'
        edt: 结束日期，格式为 'YYYYMMDD'
        data_dir: 数据目录

    Returns:
        DataFrame: 股票数据
    """
    try:
        # 构建文件路径
        file_path = os.path.join(data_dir, f"{symbol}.feather")

        # 检查文件是否存在
        if not os.path.exists(file_path):
            logger.warning(f"找不到股票数据文件: {file_path}")
            return pd.DataFrame()

        # 读取CSV文件


        df = pd.read_feather(file_path)
        df = df.sort_values(['symbol', 'dt'])
        df['returns'] = df['close'].pct_change(1)
        df['vwap'] = df['vwap'].fillna((df['close'] + df['open']) / 2)
        df['vol'] = df['vol'].fillna(0)
        df['amount'] = df['amount'].fillna((df['vwap'] * df['vol']) / 2)
        df['price']=df['close']
        # share_cols = ['total_share', 'free_share']
        # for col in share_cols:
        #     df[col] = df.groupby('symbol')[col].transform(
        #         lambda x: x.ffill().bfill()
        #     )
        df['total_share'] = df['total_share'].fillna(0).astype('float64')
        df['free_share'] = df['free_share'].fillna(0)
        mask_no_shares = df['total_share'].isna() & df['total_mv'].notna()
        df.loc[mask_no_shares, 'total_share'] = (
                df.loc[mask_no_shares, 'close'] * df.loc[mask_no_shares, 'total_share']
        ).astype('float64')
        df['free_share'] = df['free_share'].fillna(df['total_share'] * 0.8)
        df['total_mv'] = df['total_mv'].fillna(df['close'] * df['total_share'])
        df['free_mv'] = df['free_mv'].fillna(df['close'] * df['free_share'])
        df['turnover_ratio'] = df['turnover_ratio'].fillna(
            pd.Series(
                np.where(df['free_share'] > 0,
                         df['vol'] / df['free_share'] * 100,
                         0),
                index=df.index
            )
        )
        df['turnover_ratio'] = df['turnover_ratio'].clip(0, 100)

        # 6.2 市值必须为正
        df['total_mv'] = df['total_mv'].clip(lower=0)
        df['free_mv'] = df['free_mv'].clip(lower=0)

        # 6.3 流通股本不能大于总股本
        df['free_share'] = np.minimum(df['free_share'], df['total_share'])
        df.fillna(0, inplace=True)
        # 确保所有必需的列都存在
        required_columns = [
            "dt", "symbol", "close", "open", "high", "low", "pre_close", "returns",
            "vol", "amount", "vwap", "turnover_ratio", "free_share", "total_share",
            "free_mv", "total_mv"
        ]

        missing_cols = [col for col in required_columns if col not in df.columns]
        if missing_cols:
            logger.error(f"数据缺少必需列: {missing_cols}")
            return pd.DataFrame()

        # 转换日期格式
        df["dt"] = pd.to_datetime(df["dt"])

        df["industry"] = df["symbol"].apply(lambda x: INDUSTRY_MAP_10.get(x, "Other"))
        # 筛选日期范围
        start_date = pd.to_datetime(sdt)
        end_date = pd.to_datetime(edt)
        mask = (df["dt"] >= start_date) & (df["dt"] < end_date)
        df = df[mask].copy()

        # 按日期排序
        df = df.sort_values("dt").reset_index(drop=True)

        return df

    except Exception as e:
        logger.exception(f"读取股票数据失败: {symbol}")
        return pd.DataFrame()
class FactorAnalyzer:
    """因子分析器类"""
    
    def __init__(self):
        """初始化因子分析器"""
        self.codes = CODES_10
        self.factors_history = []  # 存储历史因子

        
    def update_nxb(self, df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """
        计算未来N个bar的收益率

        Args:
            df: 数据框
            **kwargs: 其他参数
                - copy: 是否复制数据框
                - nseq: 收益率周期序列
                - bp: 是否转换为基点

        Returns:
            pd.DataFrame: 更新后的数据框
        """
        if kwargs.get("copy", False):
            df = df.copy()
            
        # 检查必需列
        assert all(
            col in df.columns for col in ["dt", "symbol", "close"]
        ), "缺少必需列"
        
        # 数据预处理
        df["dt"] = pd.to_datetime(df["dt"])
        df = df.sort_values(["symbol","dt"]).reset_index(drop=True)
        
        # 计算多个周期的未来收益率
        nseq = kwargs.get("nseq", (1, 2, 3, 5, 8, 10, 13))
        for symbol, dfg in df.groupby("symbol"):
            for n in nseq:
                # 使用收益率数据计算未来收益
                dfg[f"n{n}b"] = dfg["close"].shift(-n)/dfg["close"]-1
                df.loc[dfg.index, f"n{n}b"] = dfg[f"n{n}b"].fillna(0)
                
                # 转换为基点值
                if kwargs.get("bp", False):
                    df[f"n{n}b"] *= 10000
                    
        return df
    def calculate_factor_by_path(self, path,sdt,edt,test_dt):
        """
        计算因子值

        Args:
            factor_func: 因子计算函数

        Returns:
            pd.DataFrame: 包含因子值的数据框
        """
        # 验证因子函数

        rows = []
        for symbol in tqdm(self.codes, desc="计算因子", unit="只"):
            try:
                # 获取股票数据，训练集
                df = get_stock_data(
                    symbol,
                    sdt=sdt,
                    edt=edt
                )


                # 检查数据量
                if len(df) < 300:
                    logger.warning(f"{symbol} 数据量不足")
                    continue

                rows.append(df)

            except Exception as e:
                logger.exception(f"读取数据失败：{symbol}: {e}")

        # 合并数据
        if not rows:
            return pd.DataFrame()

        dfk = pd.concat(rows)
        dfk = dfk.set_index(["symbol", "dt"]).sort_index()
        module_init=path.split('/')[-1]
        try:
            py_file = [f for f in os.listdir(path) if f.startswith('factor_0')]

            for f in py_file[:]:
                module_path = f"{module_init}.{f[:-3]}"
                module = importlib.import_module(module_path)

                if hasattr(module, f[:-3]):
                    func = getattr(module, f[:-3])
                    dfk=func(dfk)
                    print(self.verify_no_look_ahead(dfk, func, col=f"F#{f[:-3]}#DEFAULT",test_dt=test_dt))



            # def zscore(x):
            #     mean = x.mean()
            #     std = x.std()
            #     if std == 0:
            #         return x * 0
            #     return (x - mean) / std
            # cols=[col for col in dfk.columns if col.startswith("F#")]
            # for col in cols:
            #     dfk[col] = dfk.groupby("dt")[col].transform
            dfk = dfk.sort_index()
            dfk = dfk.reset_index()

            # 处理异常值
            dfk = dfk.replace([np.inf, -np.inf], np.nan)
            dfk = dfk.fillna(0)
            dfk = self.update_nxb(dfk, nseq=(1, 2, 3, 5, 8, 10, 13), bp=False)
        except Exception as e:
            logger.exception(f"因子计算失败: {e}")
            return e


        # 计算未来收益率


        return dfk
    def calculate_factor(self, factor_func):
        """
        计算因子值

        Args:
            factor_func: 因子计算函数

        Returns:
            pd.DataFrame: 包含因子值的数据框
        """
        # 验证因子函数

        rows = []
        for symbol in tqdm(self.codes, desc="计算因子", unit="只"):
            try:
                # 获取股票数据，训练集
                df = get_stock_data(
                    symbol,
                    sdt="20220101",
                    edt="20260101"
                )


                # 检查数据量
                if len(df) < 300:
                    logger.warning(f"{symbol} 数据量不足")
                    continue

                rows.append(df)
                
            except Exception as e:
                logger.exception(f"读取数据失败：{symbol}: {e}")
                
        # 合并数据
        if not rows:
            return pd.DataFrame()
            
        dfk = pd.concat(rows)
        dfk = dfk.set_index(["symbol", "dt"]).sort_index()
        try:
            dfk = factor_func(dfk)


            # def zscore(x):
            #     mean = x.mean()
            #     std = x.std()
            #     if std == 0:
            #         return x * 0
            #     return (x - mean) / std
            # cols=[col for col in dfk.columns if col.startswith("F#")]
            # for col in cols:
            #     dfk[col] = dfk.groupby("dt")[col].transform
            dfk = dfk.sort_index()
            dfk = dfk.reset_index()

            # 处理异常值
            dfk = dfk.replace([np.inf, -np.inf], np.nan)
            dfk = dfk.fillna(0)
            dfk = self.update_nxb(dfk, nseq=(1, 2, 3, 5, 8, 10, 13), bp=False)
        except Exception as e:
            logger.exception(f"因子计算失败: {e}")
            return e


        # 计算未来收益率

        
        return dfk


    def ic(self,
           df: pd.DataFrame,
           y_col: str = "n1b",
           x_col: str = str,
           method: str = "pearson",
           **kwargs) -> Dict:
        """
        计算因子IC值

        Args:
            df: 数据框
            x_col: 因子列名
            y_col: 目标变量列名
            method: 相关系数计算方法
            **kwargs: 其他参数

        Returns:
            Dict: IC统计信息
        """

        dt_col = kwargs.pop("dt_col", "dt")
        tqdm.pandas(desc="计算IC值")

        # 按时间计算ICimport warnings
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=RuntimeWarning)

                # 按时间计算IC
            s = df.groupby(dt_col).progress_apply(
                    lambda row: row[x_col].corr(row[y_col], method=method)
            )

        df_ic = pd.DataFrame(s, columns=["ic"]).reset_index()

        # 初始化结果
        res = {
            "x_col": x_col,
            "y_col": y_col,
            "method": method,
            "ic_mean": 0,
            "ic_std": 0,
            "ic_ir": 0,
            "ic_win": 0,
            "ic_2%": 0
        }
        
        if df_ic.empty or len(df_ic) == 0:
            return res
            
        # 计算统计量
        df_ic = df_ic[~df_ic["ic"].isnull()].copy()
        ic_avg = df_ic["ic"].mean()
        ic_std = df_ic["ic"].std()
        if df_ic.empty or len(df_ic) == 0:
            return res
        res.update({
            "ic_mean": round(ic_avg, 4),
            "ic_std": round(ic_std, 4),
            "ic_ir": round(ic_avg / ic_std, 4) if ic_std != 0 else 0,
            "ic_win": round(len(df_ic[df_ic["ic"] * np.sign(ic_avg) > 0]) / len(df_ic), 4),
            "ic_2%": round(len(df_ic[df_ic["ic"].abs() > 0.02]) / len(df_ic), 4)
        })
        
        return res

    def ts_ic(self,
              df: pd.DataFrame,
              y_col: str = "n1b",
              x_col: str = str,
              method: str = "pearson",
              **kwargs) -> Dict:
        """
        计算时序IC值

        Args:
            df: 数据框
            x_col: 因子列名
            y_col: 目标变量列名
            method: 相关系数计算方法
            **kwargs: 其他参数

        Returns:
            Dict: 时序IC统计信息
        """

        symbol_col = kwargs.pop("symbol_col", "symbol")
        tqdm.pandas(desc="计算时序IC值")

        # 按标的计算时序IC
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=RuntimeWarning)

            # 按标的计算时序IC
            s = df.groupby(symbol_col).progress_apply(
                lambda row: row[x_col].corr(row[y_col], method=method)
            )

        df_ts_ic = pd.DataFrame(s, columns=["ts_ic"]).reset_index()

        # 初始化结果
        res = {
            "x_col": x_col,
            "y_col": y_col,
            "method": method,
            "ts_ic_mean": 0,
            "ts_ic_std": 0,
            "ts_ic_ir": 0,
            "ts_ic_win": 0,
            "ts_ic_2%": 0
        }

        if df_ts_ic.empty or len(df_ts_ic) == 0:
            return res

        # 计算统计量
        df_ts_ic = df_ts_ic[~df_ts_ic["ts_ic"].isnull()].copy()

        if df_ts_ic.empty or len(df_ts_ic) == 0:
            return res

        ts_ic_avg = df_ts_ic["ts_ic"].mean()
        ts_ic_std = df_ts_ic["ts_ic"].std()

        res.update({
            "ts_ic_mean": round(ts_ic_avg, 4),
            "ts_ic_std": round(ts_ic_std, 4),
            "ts_ic_ir": round(ts_ic_avg / ts_ic_std, 4) if ts_ic_std != 0 else 0,
            "ts_ic_win": round(len(df_ts_ic[df_ts_ic["ts_ic"] * np.sign(ts_ic_avg) > 0]) / len(df_ts_ic), 4),
            "ts_ic_2%": round(len(df_ts_ic[df_ts_ic["ts_ic"].abs() > 0.02]) / len(df_ts_ic), 4)
        })

        return res
    def correlation(self,
                   df: pd.DataFrame,
                   x_col: str,
                   y_col: str,
                   method: str = "pearson",
                   **kwargs) -> Dict:
        """
        计算两个因子的相关性

        Args:
            df: 数据框
            x_col: 第一个因子列名
            y_col: 第二个因子列名
            method: 相关系数计算方法
            **kwargs: 其他参数

        Returns:
            Dict: 相关性统计信息
        """
        dt_col = kwargs.pop("dt_col", "dt")
        tqdm.pandas(desc="计算相关性")

        # 按时间计算IC
        s = df.groupby(dt_col).progress_apply(
            lambda row: row[x_col].corr(row[y_col], method=method)
        )
        df_corr = pd.DataFrame(s, columns=["correlation"]).reset_index()

        
        # 计算统计量
        mean_corr = df_corr["correlation"].mean()
        std_corr = df_corr["correlation"].std()
        max_abs_corr = df_corr["correlation"].abs().max()
        
        return {
            "mean_correlation": mean_corr,
            "std_correlation": std_corr,
            "max_abs_corr": max_abs_corr
        }

    def cross_normalize(self, df, x_col, **kwargs):
        """
        对输入的DataFrame中的指定列进行标准化

        Args:
            df (pd.DataFrame): 输入的DataFrame
            x_col (str): 需要标准化的列名
            **kwargs:
                winsorize (bool): 是否进行缩尾处理，默认False
                q (float): 缩尾比例，默认0.05
                method (str): 标准化方法，可选'zscore', 'max_min', 'sum'等，默认'zscore'
                n (int): 用于rank_c方法的前后n名设置，默认3

        Returns:
            np.ndarray: 标准化后的值数组
        """
        import pandas as pd
        import numpy as np
        from scipy import stats

        assert df[x_col].isna().sum() == 0, f"因子有缺失值，缺失数量为：{df[x_col].isna().sum()}"

        # 获取参数
        winsorize = kwargs.get("winsorize", False)  # 是否进行缩尾处理
        q = kwargs.get("q", 0.05)  # 缩尾比例
        method = kwargs.get("method", "zscore")  # 标准化方法
        n = kwargs.get("n", 3)  # 用于rank_c方法的前后n名设置

        # 创建结果数组，用于存储标准化后的值
        result = np.zeros(len(df))

        # 按日期分组处理数据（向量化版本）
        for dt, dt_group in df.groupby("dt"):
            # 当前组在原始DataFrame中的索引
            dt_indices = dt_group.index

            # 提取当前时间截面的数据
            x_values = dt_group[x_col].values

            # 检查数据点数量
            if len(x_values) <= 1:
                print('权重化失败')  # 避免只有一个值的情况
                continue

            # 可选的缩尾处理（向量化）
            if winsorize:
                lower, upper = np.quantile(x_values, q), np.quantile(x_values, 1 - q)
                x_values = np.clip(x_values, lower, upper)

            # 根据方法选择标准化处理
            if method == "zscore":
                # 计算z分数
                mean = np.mean(x_values)
                std = np.std(x_values)

                if std == 0:  # 防止除以零
                    normalized = np.zeros_like(x_values)
                else:
                    normalized = (x_values - mean) / std

            elif method == "zscore_clip":
                # 计算z分数并裁剪到[-1, 1]
                mean = np.mean(x_values)
                std = np.std(x_values)

                if std == 0:
                    normalized = np.zeros_like(x_values)
                else:
                    normalized = (x_values - mean) / std
                    normalized = np.clip(normalized, -1, 1)

            elif method == "zscore_maxmin":
                # 计算z分数后根据最大绝对值缩放
                mean = np.mean(x_values)
                std = np.std(x_values)

                if std == 0:
                    normalized = np.zeros_like(x_values)
                else:
                    z = (x_values - mean) / std
                    max_abs = max(abs(np.max(z)), abs(np.min(z)))

                    if max_abs > 0:
                        normalized = z / max_abs
                    else:
                        normalized = z

            elif method == "max_min":
                # 根据最大绝对值缩放到[-1, 1]
                if np.max(x_values) == np.min(x_values):
                    normalized = np.zeros_like(x_values)
                else:
                    max_abs = max(abs(np.max(x_values)), abs(np.min(x_values)))

                    if max_abs > 0:
                        normalized = x_values / max_abs
                    else:
                        normalized = x_values

            elif method == "sum":
                # 按绝对值之和归一化
                sum_x = np.sum(np.abs(x_values))

                if sum_x == 0:
                    normalized = np.zeros_like(x_values)
                else:
                    normalized = x_values / sum_x

            elif method == "rank_s":
                # 转换为百分比排名并缩放到[-1, 1]
                ranks = stats.rankdata(x_values) / len(x_values)
                normalized = 2 * (ranks - 0.5 / len(x_values)) - 1

            elif method == "rank_balanced":
                # 更平衡的转换，减轻极端值影响
                ranks = stats.rankdata(x_values) / len(x_values)
                normalized = np.sign(ranks - 0.5) * np.sqrt(2 * np.abs(ranks - 0.5))

            elif method == "rank_c":
                # 自定义排名方法（前n名和后n名加权）
                # 计算升序和降序排名
                rank_asc = stats.rankdata(x_values, method='ordinal')
                rank_desc = stats.rankdata(-x_values, method='ordinal')

                # 创建结果数组
                normalized = np.zeros_like(x_values, dtype=float)

                # 处理前n名(最大的n个值)
                top_mask = (rank_desc <= n)
                if np.any(top_mask):
                    normalized[top_mask] = (n - (rank_desc[top_mask] - 1)) / n

                # 处理后n名(最小的n个值)
                bottom_mask = (rank_asc <= n)
                if np.any(bottom_mask):
                    normalized[bottom_mask] = -((n - (rank_asc[bottom_mask] - 1)) / n)

            elif method == "rank_q":
                # 这里涉及到feature_cross_layering函数，需要单独处理
                # 我们将此处略过，保持原有逻辑，因为它需要外部函数
                # 返回原始df[x_col].values
                return df[x_col].values

            else:
                raise ValueError(f"不支持的标准化方法: {method}. 支持的方法有: 'zscore', 'max_min', 'sum'等")

            # 存储标准化后的值（四舍五入到2位小数）
            result[dt_indices] = np.round(normalized, 2)

        return result

    def get_backtest(self,arg):
        """
        Processes a single factor's backtest.
        Receives a pre-formatted DataFrame and the original factor column name.

        Args:
            arg (tuple): (df_local, col)
                df_local (pd.DataFrame): DataFrame with columns ['dt', 'symbol', 'price', 'weight'].
                col (str): The original name of the factor column used as 'weight'.

        Returns:
            tuple: (pd.DataFrame(metrics), col) or (pd.DataFrame(), col) on error.
        """

        df_local, col = arg  # Unpack the DataFrame and column name

        try:
            # Instantiate and run the backtest exactly as before
            # n_jobs=1 within WeightBacktest as the parallelism is handled outside
            wb = WeightBacktest(df_local, digits=2, fee_rate=0, n_jobs=1, yearly_days=365)
            metrics = wb.stats  # Access the stats attribute

            # Convert metrics dictionary to a single-row DataFrame
            metrics_df = pd.DataFrame([metrics])

            del wb, df_local  # Explicitly delete large objects passed/created in worker
            gc.collect()

            return metrics_df, col  # Return the result and the column name

        except Exception as e:
            print(f"Error in get_backtest for factor {col}: {type(e).__name__} - {e}")
            # traceback.print_exc() # Uncomment for full traceback in worker errors
            # Return an empty DataFrame to signal failure gracefully
            return pd.DataFrame(), col
    def evaluate_factor_blocked(self, df, n_jobs=None):
        """
        分块计算因子回测指标 (Parallelized version using ProcessPoolExecutor).

        Args:
            df (pd.DataFrame): 输入 DataFrame (包含 'dt', 'symbol', 'price', 'target_1', F#...).
            split_time (str or pd.Timestamp): The time to split training data (inclusive).
            n_jobs (int, optional): 并行进程数. Defaults to CPU count - 1.
            mp_context (str): Multiprocessing context ('fork', 'spawn'). Defaults to 'spawn'.
                               'spawn' is generally safer across platforms.

        Returns:
            pd.DataFrame: 包含所有因子回测指标的DataFrame.
        """
        if n_jobs is None:
            n_jobs = max(1, multiprocessing.cpu_count() - 1)
        if n_jobs <= 0:
            n_jobs = 1

        print(f"启动因子评估 (Parallelized, 线程数: {n_jobs}, Context: {mp_context})")
        start_time = pytime.time()

        try:
            # --- 1. Input Validation and Data Prep ---
            required_cols = ['dt', 'symbol', 'price', 'target_1']  # Checking 'target_1' as per original
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                raise ValueError(f"输入DataFrame缺少必需列: {missing_cols}")

            factor_columns = [col for col in df.columns if col.startswith("F#")]

            if not factor_columns:
                print("未找到因子列 (以'F#'开头).")
                return pd.DataFrame()

            print(f"找到 {len(factor_columns)} 个因子列.")

            # Prepare the training data subset (df1)
            try:
                df['dt'] = pd.to_datetime(df['dt'])  # Ensure dt is datetime

                # Filter data based on the split time
                df1 = df
                # Select only base columns needed by the worker + all factor columns initially
                base_cols_for_worker = ['dt', 'symbol', 'price']
                df1_subset = df1[base_cols_for_worker + factor_columns].copy()
                del df1  # Free memory early
                gc.collect()

            except Exception as e:
                raise ValueError(f"Error preparing training data subset (df1): {e}")

            cols=[f for f in df.columns if f.startswith("F#")]


            # --- 3. Process Each Factor Block ---
            eva_all_factor_dfs = []  # Store resulting metrics DataFrames
            tasks = []
            for col in cols:
                # Create the specific DataFrame needed by get_backtest for THIS factor
                df_for_worker = df1_subset[base_cols_for_worker + [col]].copy()
                df_for_worker.rename(columns={col: 'weight'}, inplace=True)
                tasks.append((df_for_worker, col))


            n_tasks = len(tasks)
            # A reasonable default chunksize calculation
            chunksize = max(1, n_tasks // (n_jobs * chunksize_n))  # More conservative chunking
            chunksize = min(chunksize, chunksize_m)  # Cap chunksize
            print(f"  提交 {n_tasks} 个任务 (chunksize={chunksize})...")

            evaluate_dfs_block = []  # Collect results for this block
            # Get the specified multiprocessing context
            process_context = multiprocessing.get_context(mp_context)
            with ProcessPoolExecutor(
                    max_workers=n_jobs,
                    mp_context=process_context  # Use the specified context
            ) as executor:
                # Use executor.map for potentially better memory management with large iterables
                future_results = executor.map(
                    self.get_backtest,  # Target worker function (unchanged)
                    tasks,
                    chunksize=chunksize
                )
                # Collect valid results using tqdm for progress
                for metrics_df, factor_name in tqdm(future_results, total=n_tasks,
                                                    desc=f"metric计算", leave=True):
                    # Check if a valid, non-empty DataFrame was returned
                    if metrics_df is not None and isinstance(metrics_df, pd.DataFrame) and not metrics_df.empty:
                        # Add identifying columns here before appending

                        metrics_df.insert(0, 'factor', factor_name)
                        evaluate_dfs_block.append(metrics_df)
                    # else: # Optional logging for skipped/failed factors
                    #     print(f"  因子 {factor_name} 未返回有效结果或结果为空.")

            # Extend the main results list with the results from this block
            eva_all_factor_dfs.extend(evaluate_dfs_block)
            del tasks, evaluate_dfs_block  # Explicitly free memory from task list and block results
            gc.collect()




            # --- 4. Combine Final Results ---
            if not eva_all_factor_dfs:
                print("未计算出任何有效回测结果.")
                eva_result_df = pd.DataFrame()
            else:
                print("\n合并所有因子回测结果...")
                try:
                    # Concatenate results. ignore_index=True since each result DF is a single row.
                    eva_result_df = pd.concat(eva_all_factor_dfs, ignore_index=True)
                    # Optional: Sort results for consistency
                    eva_result_df.sort_values(by=['factor'], inplace=True)
                except Exception as concat_err:
                    print(f"合并回测结果时出错: {concat_err}")
                    traceback.print_exc()
                    eva_result_df = pd.DataFrame()  # Return empty on merge error

        except Exception as main_e:
            print(f"\n因子评估过程中发生严重错误: {main_e}")
            traceback.print_exc()
            eva_result_df = pd.DataFrame()  # Return empty on major failure
        finally:
            # Cleanup the potentially large subset DataFrame
            if 'df1_subset' in locals():
                del df1_subset
            gc.collect()
            print(f"\n因子评估总耗时: {pytime.time() - start_time:.2f} 秒.")

        return eva_result_df
    def verify_no_look_ahead(self,data,func,col,test_dt):
        """验证因子是否有未来函数"""
        # 选择一个测试日期
        test_date = test_dt

        # 只使用截止到test_date的数据
        data1 = data[data.index.get_level_values('dt') <= test_date].copy()
        factor1 = func(data1)

        # 使用包含未来数据的完整数据
        factor2 = func(data.copy())

        # 比较test_date当天的因子值
        factor1_value = factor1.loc[factor1.index.get_level_values('dt') == test_date][col]
        factor2_value = factor2.loc[factor2.index.get_level_values('dt') == test_date][col]

        # 如果两者相等，说明没有未来函数
        if np.allclose(factor1_value, factor2_value, equal_nan=True):
            print(f"{col}✅ 没有未来函数")
        else:
            print(f"{col}❌ 存在未来函数")


if __name__ == "__main__":
    d='C:/Users/Administrator/PycharmProjects/factor_mining/Deepseekv3'

    f_a=FactorAnalyzer()
    df = f_a.calculate_factor_by_path(d,sdt='2022-01-01',edt='2025-06-01',test_dt='2024-01-01')
    df = df.replace(True, 1)
    df = df.replace(False, -1)
    py_file = [f for f in os.listdir(d) if f.startswith('factor_0')]
    ic_mean = []
    ic_dict={}
    for f in py_file[:]:
        res=f_a.ic(df=df, x_col=f"F#{f[:-3]}#DEFAULT")
        ic_mean.append(abs(res["ic_mean"]))
        ic_dict[f"F#{f[:-3]}#DEFAULT"] = res
        print(res)
    print(np.mean(ic_mean))

    cols=[f for f in df.columns if f.startswith('F#')]
    for col in cols:
        print(col)
        df[col]=f_a.cross_normalize(df,col,method='zscore')
        if ic_dict[col]["ic_mean"]<0:
            df[col]=-df[col]
    df['target_1']=df['n1b']
    metric_df=f_a.evaluate_factor_blocked(df,n_jobs=10)
    metric_df.to_csv(f'{d}/metric.csv',encoding='utf-8-sig', index=False)

    top20_sharpe = metric_df.nlargest(20, '夏普')


    top20_factors = top20_sharpe['factor'].tolist()

    print(f"Top 20 factors by Sharpe ratio: {top20_factors}")
    df['F#total'] = df[top20_factors].mean(axis=1, skipna=True)
    metric_df = f_a.evaluate_factor_blocked(df, n_jobs=10)
    metric_df.to_csv(f'{d}/metric.csv', encoding='utf-8-sig', index=False)

