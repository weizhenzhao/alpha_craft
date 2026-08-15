#!/usr/bin/env python3
"""
将 history_quotes() 的历史行情与 basic_data() 的基础数据（ths_stock_short_name_stock）通过 thscode 关联。
"""

import requests
import json
from datetime import date, timedelta
import pandas as pd

# 取消panda科学计数法,保留4位有效小数位
pd.set_option('float_format', lambda x: '%.2f' % x)
pd.set_option('display.unicode.ambiguous_as_wide', True)
pd.set_option('display.unicode.east_asian_width', True)
pd.set_option('display.max_columns', 20)
pd.set_option('display.width', 500)

# Token
getAccessTokenUrl = 'https://quantapi.51ifind.com/api/v1/get_access_token'
refreshtoken =""
getAccessTokenHeader = {"Content-Type": "application/json", "refresh_token": refreshtoken}
getAccessTokenResponse = requests.post(url=getAccessTokenUrl, headers=getAccessTokenHeader)
print(json.loads(getAccessTokenResponse.content))
accessToken = json.loads(getAccessTokenResponse.content)['data']['access_token']
thsHeaders = {"Content-Type": "application/json", "access_token": accessToken}


# 中证800股票编码
# codes = "000906.SH,600000.SH"
codes = "600000.SH,600004.SH,600008.SH,600009.SH,600010.SH,600011.SH,600015.SH,600016.SH,600018.SH,600019.SH,600021.SH,600023.SH,600025.SH,600026.SH,600027.SH,600028.SH,600029.SH,600030.SH,600031.SH,600032.SH,600036.SH,600038.SH,600039.SH,600048.SH,600050.SH,600060.SH,600061.SH,600062.SH,600066.SH,600085.SH,600089.SH,600095.SH,600098.SH,600100.SH,600104.SH,600105.SH,600109.SH,600111.SH,600115.SH,600118.SH,600126.SH,600131.SH,600132.SH,600141.SH,600143.SH,600150.SH,600153.SH,600157.SH,600160.SH,600161.SH,600166.SH,600170.SH,600171.SH,600176.SH,600177.SH,600183.SH,600188.SH,600196.SH,600208.SH,600219.SH,600221.SH,600233.SH,600256.SH,600276.SH,600282.SH,600292.SH,600295.SH,600298.SH,600299.SH,600309.SH,600312.SH,600316.SH,600329.SH,600332.SH,600339.SH,600346.SH,600348.SH,600350.SH,600352.SH,600362.SH,600363.SH,600369.SH,600372.SH,600377.SH,600378.SH,600380.SH,600390.SH,600392.SH,600398.SH,600406.SH,600415.SH,600426.SH,600435.SH,600436.SH,600438.SH,600460.SH,600482.SH,600483.SH,600486.SH,600489.SH,600497.SH,600498.SH,600499.SH,600511.SH,600515.SH,600516.SH,600517.SH,600519.SH,600521.SH,600522.SH,600535.SH,600536.SH,600546.SH,600547.SH,600549.SH,600562.SH,600563.SH,600566.SH,600570.SH,600578.SH,600582.SH,600583.SH,600584.SH,600585.SH,600588.SH,600595.SH,600598.SH,600600.SH,600601.SH,600602.SH,600606.SH,600637.SH,600642.SH,600655.SH,600660.SH,600663.SH,600674.SH,600685.SH,600688.SH,600690.SH,600699.SH,600704.SH,600707.SH,600711.SH,600737.SH,600741.SH,600754.SH,600760.SH,600763.SH,600764.SH,600765.SH,600795.SH,600801.SH,600803.SH,600808.SH,600809.SH,600816.SH,600820.SH,600845.SH,600848.SH,600862.SH,600863.SH,600871.SH,600873.SH,600875.SH,600879.SH,600884.SH,600885.SH,600886.SH,600887.SH,600893.SH,600900.SH,600901.SH,600905.SH,600906.SH,600909.SH,600918.SH,600919.SH,600926.SH,600927.SH,600930.SH,600938.SH,600941.SH,600958.SH,600967.SH,600968.SH,600970.SH,600977.SH,600985.SH,600988.SH,600989.SH,600995.SH,600998.SH,600999.SH,601000.SH,601001.SH,601006.SH,601009.SH,601012.SH,601016.SH,601018.SH,601019.SH,601021.SH,601058.SH,601059.SH,601066.SH,601077.SH,601088.SH,601098.SH,601099.SH,601100.SH,601106.SH,601108.SH,601111.SH,601112.SH,601117.SH,601118.SH,601127.SH,601128.SH,601136.SH,601138.SH,601139.SH,601155.SH,601156.SH,601162.SH,601166.SH,601169.SH,601179.SH,601186.SH,601198.SH,601211.SH,601212.SH,601216.SH,601225.SH,601228.SH,601229.SH,601233.SH,601236.SH,601238.SH,601288.SH,601298.SH,601318.SH,601319.SH,601328.SH,601336.SH,601360.SH,601377.SH,601390.SH,601398.SH,601399.SH,601456.SH,601555.SH,601567.SH,601577.SH,601598.SH,601600.SH,601601.SH,601607.SH,601608.SH,601611.SH,601615.SH,601618.SH,601628.SH,601633.SH,601658.SH,601665.SH,601666.SH,601668.SH,601669.SH,601688.SH,601689.SH,601696.SH,601698.SH,601699.SH,601717.SH,601727.SH,601728.SH,601766.SH,601788.SH,601799.SH,601800.SH,601808.SH,601816.SH,601818.SH,601825.SH,601838.SH,601857.SH,601865.SH,601866.SH,601868.SH,601869.SH,601872.SH,601877.SH,601878.SH,601880.SH,601881.SH,601888.SH,601898.SH,601899.SH,601901.SH,601916.SH,601919.SH,601928.SH,601939.SH,601958.SH,601966.SH,601985.SH,601988.SH,601990.SH,601991.SH,601995.SH,601997.SH,601998.SH,603000.SH,603019.SH,603049.SH,603077.SH,603087.SH,603092.SH,603119.SH,603129.SH,603156.SH,603160.SH,603175.SH,603179.SH,603225.SH,603233.SH,603256.SH,603259.SH,603260.SH,603288.SH,603290.SH,603296.SH,603298.SH,603308.SH,603338.SH,603341.SH,603345.SH,603369.SH,603379.SH,603392.SH,603444.SH,603486.SH,603501.SH,603529.SH,603565.SH,603568.SH,603589.SH,603596.SH,603605.SH,603606.SH,603650.SH,603658.SH,603659.SH,603688.SH,603699.SH,603728.SH,603737.SH,603766.SH,603786.SH,603799.SH,603806.SH,603816.SH,603833.SH,603858.SH,603885.SH,603893.SH,603899.SH,603920.SH,603939.SH,603979.SH,603986.SH,603993.SH,605117.SH,605358.SH,605499.SH,605589.SH,688002.SH,688008.SH,688009.SH,688012.SH,688017.SH,688018.SH,688019.SH,688027.SH,688036.SH,688037.SH,688041.SH,688047.SH,688052.SH,688065.SH,688072.SH,688082.SH,688099.SH,688111.SH,688114.SH,688120.SH,688122.SH,688126.SH,688166.SH,688169.SH,688172.SH,688180.SH,688183.SH,688187.SH,688188.SH,688192.SH,688200.SH,688213.SH,688220.SH,688223.SH,688234.SH,688235.SH,688248.SH,688256.SH,688266.SH,688271.SH,688278.SH,688281.SH,688295.SH,688297.SH,688301.SH,688303.SH,688313.SH,688318.SH,688322.SH,688331.SH,688336.SH,688343.SH,688347.SH,688349.SH,688361.SH,688363.SH,688375.SH,688385.SH,688387.SH,688396.SH,688411.SH,688425.SH,688469.SH,688472.SH,688475.SH,688498.SH,688506.SH,688520.SH,688521.SH,688538.SH,688561.SH,688563.SH,688568.SH,688578.SH,688582.SH,688599.SH,688608.SH,688615.SH,688617.SH,688629.SH,688676.SH,688692.SH,688702.SH,688708.SH,688709.SH,688728.SH,688772.SH,688777.SH,688778.SH,688819.SH,688981.SH,689009.SH,000001.SZ,000002.SZ,000009.SZ,000021.SZ,000027.SZ,000032.SZ,000034.SZ,000039.SZ,000050.SZ,000060.SZ,000062.SZ,000063.SZ,000088.SZ,000100.SZ,000155.SZ,000157.SZ,000166.SZ,000301.SZ,000333.SZ,000338.SZ,000400.SZ,000408.SZ,000415.SZ,000423.SZ,000425.SZ,000429.SZ,000513.SZ,000519.SZ,000528.SZ,000537.SZ,000538.SZ,000539.SZ,000559.SZ,000568.SZ,000582.SZ,000591.SZ,000596.SZ,000598.SZ,000617.SZ,000623.SZ,000625.SZ,000629.SZ,000630.SZ,000651.SZ,000657.SZ,000661.SZ,000683.SZ,000703.SZ,000708.SZ,000709.SZ,000723.SZ,000725.SZ,000728.SZ,000729.SZ,000733.SZ,000737.SZ,000738.SZ,000739.SZ,000750.SZ,000768.SZ,000776.SZ,000783.SZ,000785.SZ,000786.SZ,000792.SZ,000800.SZ,000807.SZ,000825.SZ,000830.SZ,000831.SZ,000858.SZ,000878.SZ,000883.SZ,000887.SZ,000893.SZ,000895.SZ,000898.SZ,000921.SZ,000932.SZ,000937.SZ,000938.SZ,000951.SZ,000959.SZ,000960.SZ,000963.SZ,000967.SZ,000975.SZ,000977.SZ,000983.SZ,000987.SZ,000988.SZ,000997.SZ,000999.SZ,001203.SZ,001221.SZ,001280.SZ,001286.SZ,001309.SZ,001386.SZ,001389.SZ,001391.SZ,001696.SZ,001965.SZ,001979.SZ,002001.SZ,002007.SZ,002008.SZ,002025.SZ,002027.SZ,002028.SZ,002032.SZ,002044.SZ,002049.SZ,002050.SZ,002056.SZ,002064.SZ,002065.SZ,002074.SZ,002078.SZ,002085.SZ,002120.SZ,002126.SZ,002130.SZ,002131.SZ,002138.SZ,002142.SZ,002152.SZ,002153.SZ,002155.SZ,002157.SZ,002179.SZ,002185.SZ,002195.SZ,002202.SZ,002203.SZ,002223.SZ,002230.SZ,002236.SZ,002241.SZ,002244.SZ,002252.SZ,002261.SZ,002262.SZ,002265.SZ,002266.SZ,002271.SZ,002273.SZ,002281.SZ,002299.SZ,002304.SZ,002311.SZ,002312.SZ,002318.SZ,002335.SZ,002340.SZ,002352.SZ,002353.SZ,002371.SZ,002384.SZ,002402.SZ,002407.SZ,002409.SZ,002410.SZ,002414.SZ,002415.SZ,002422.SZ,002423.SZ,002429.SZ,002430.SZ,002432.SZ,002436.SZ,002444.SZ,002460.SZ,002461.SZ,002463.SZ,002465.SZ,002466.SZ,002472.SZ,002475.SZ,002487.SZ,002493.SZ,002500.SZ,002508.SZ,002517.SZ,002532.SZ,002558.SZ,002568.SZ,002583.SZ,002594.SZ,002600.SZ,002601.SZ,002602.SZ,002603.SZ,002608.SZ,002624.SZ,002625.SZ,002648.SZ,002670.SZ,002673.SZ,002683.SZ,002709.SZ,002714.SZ,002736.SZ,002738.SZ,002739.SZ,002756.SZ,002773.SZ,002797.SZ,002812.SZ,002821.SZ,002831.SZ,002837.SZ,002841.SZ,002850.SZ,002851.SZ,002916.SZ,002920.SZ,002926.SZ,002938.SZ,002939.SZ,002945.SZ,002966.SZ,002984.SZ,003021.SZ,003022.SZ,003031.SZ,003035.SZ,003816.SZ,300001.SZ,300002.SZ,300003.SZ,300012.SZ,300014.SZ,300015.SZ,300017.SZ,300024.SZ,300033.SZ,300037.SZ,300054.SZ,300058.SZ,300059.SZ,300073.SZ,300100.SZ,300115.SZ,300122.SZ,300124.SZ,300136.SZ,300140.SZ,300142.SZ,300144.SZ,300146.SZ,300207.SZ,300223.SZ,300251.SZ,300274.SZ,300285.SZ,300308.SZ,300316.SZ,300339.SZ,300346.SZ,300373.SZ,300383.SZ,300390.SZ,300394.SZ,300395.SZ,300408.SZ,300413.SZ,300418.SZ,300432.SZ,300433.SZ,300442.SZ,300450.SZ,300454.SZ,300458.SZ,300474.SZ,300475.SZ,300476.SZ,300487.SZ,300496.SZ,300498.SZ,300502.SZ,300548.SZ,300558.SZ,300567.SZ,300570.SZ,300604.SZ,300620.SZ,300623.SZ,300627.SZ,300628.SZ,300661.SZ,300666.SZ,300676.SZ,300677.SZ,300679.SZ,300699.SZ,300718.SZ,300724.SZ,300735.SZ,300748.SZ,300750.SZ,300751.SZ,300757.SZ,300759.SZ,300760.SZ,300763.SZ,300803.SZ,300832.SZ,300857.SZ,300866.SZ,300888.SZ,300896.SZ,300919.SZ,300953.SZ,300957.SZ,300972.SZ,300999.SZ,301165.SZ,301200.SZ,301236.SZ,301269.SZ,301301.SZ,301308.SZ,301358.SZ,301377.SZ,301498.SZ,301526.SZ,301536.SZ,301606.SZ,301611.SZ,302132.SZ"

# 中证800股票指标
indicators = "preClose,open,high,low,close,avgPrice,change,changeRatio,volume,amount,turnoverRatio,totalCapital,pe"

# 中证800股票指标 中文解析
col_rename = {
    'time': '时间',
    'open': '开盘价(元)',
    'high': '最高价(元)',
    'low': '最低价(元)',
    'close': '收盘价(元)',
    'avgPrice': '均价(元)',
    'preClose': '前收盘价(元)',
    'change': '涨跌(元)',
    'changeRatio': '涨跌幅(%)',
    'volume': '成交量(万股)',
    'amount': '成交金额(万元)',
    'totalCapital': '总市值(万元)',
    'pe': 'PE市盈率',
    'turnoverRatio': '换手率(%)'
}


codes_index = "000906.SH"

# 中证800指数指标
indicators_index = 'open,high,low,close,change,changeRatio,volume,amount'

# 中证800指数指标 中文解析
col_rename_index = {
    'time': '交易日期',
    'open': '开盘点位',
    'high': '最高点位',
    'low': '最低点位',
    'close': '收盘价',
    'change': '涨跌',
    'changeRatio': '涨跌幅',
    'volume': '成交量(股)',
    'amount': '成交额(元,CNY)'
}


def history_quotes(codes,indicators,col_rename):
    """获取历史行情，返回含 thscode 的 DataFrame"""
    thsUrl = 'https://quantapi.51ifind.com/api/v1/cmd_history_quotation'
    # thsUrl = 'https://quantapi.51ifind.com/api/v1/history_data'
    thsPara = {
        "codes": codes,
        "indicators": indicators,
        # "startdate": (date.today()).strftime("%Y-%m-%d"),
        # "enddate": (date.today()).strftime("%Y-%m-%d"),
        "startdate": '2026-06-10',
        "enddate": '2026-06-10',
        "functionpara": {"Fill": "Previous", "CPS": "2"}
    }
    thsResponse = requests.post(url=thsUrl, json=thsPara, headers=thsHeaders)
    data = json.loads(thsResponse.content)
    tables = data['tables']
    pd_list = []
    for item in tables:
        table = item['table'].copy()
        table['time'] = item['time']
        table['thscode'] = item['thscode']
        tmp_pd = pd.DataFrame(table)
        pd_list.append(tmp_pd)
    pd_hist = pd.concat(pd_list, ignore_index=True)
    print(pd_hist.head(10))

    # 列名重命名
    pd_hist.rename(columns=col_rename, inplace=True)
    return pd_hist


def basic_data():
    """获取基础数据（ths_stock_short_name_stock），返回含 thscode 的 DataFrame"""
    thsUrl = 'https://quantapi.51ifind.com/api/v1/basic_data_service'
    thsPara = {
        "codes": codes,
        "indipara": [
            {"indicator": "ths_stock_short_name_stock", "indiparams": []}
        ]
    }
    thsResponse = requests.post(url=thsUrl, json=thsPara, headers=thsHeaders)
    data = json.loads(thsResponse.content)
    tables = data['tables']
    pd_list = []
    for item in tables:
        table = item['table'].copy()
        table['thscode'] = item['thscode']
        tmp_pd = pd.DataFrame(table)
        pd_list.append(tmp_pd)
    pd_basic = pd.concat(pd_list, ignore_index=True)
    return pd_basic


def merge_quotes_with_basic(df_quotes: pd.DataFrame, df_basic: pd.DataFrame) -> pd.DataFrame:
    """
    用 thscode 将历史行情与基础数据关联。
    df_quotes: history_quotes() 输出，含 thscode
    df_basic: basic_data() 输出，含 thscode、ths_stock_short_name_stock
    """
    df_quotes = df_quotes.merge(
        df_basic[['thscode', 'ths_stock_short_name_stock']],
        on='thscode',
        how='left'
    )
    df_quotes.rename(columns={
        'ths_stock_short_name_stock': '简称',
        'thscode': '代码'
    }, inplace=True)
    return df_quotes





def main():
    print("获取历史行情...")
    df_quotes = history_quotes(codes,indicators,col_rename)

        # 总市值
    totalCapital = pd.to_numeric(df_quotes['总市值(万元)'], errors='coerce').fillna(0).values
    df_quotes['总市值(万元)'] = totalCapital / 10000.0

    # 成交量
    volume = pd.to_numeric(df_quotes['成交量(万股)'], errors='coerce').fillna(0).values
    df_quotes['成交量(万股)'] = volume / 10000.0

    # 成交金额
    amount = pd.to_numeric(df_quotes['成交金额(万元)'], errors='coerce').fillna(0).values
    df_quotes['成交金额(万元)'] = amount / 10000.0
    print(f"  历史行情: {len(df_quotes)} 行")

    print("获取基础数据（股票简称）...")
    df_basic = basic_data()
    print(f"  基础数据: {len(df_basic)} 行")

    print("按 thscode 关联...")
    df_merged = merge_quotes_with_basic(df_quotes, df_basic)
    print(f"  合并后: {len(df_merged)} 行")

    # 按指定顺序排列列
    col_order = [
        '代码', '简称', '时间',
        '开盘价(元)', '最高价(元)', '最低价(元)', '收盘价(元)', '均价(元)', '前收盘价(元)',
        '涨跌(元)', '涨跌幅(%)',
        '成交量(万股)', '成交金额(万元)', '总市值(万元)', 'PE市盈率', '换手率(%)'
    ]
    df_merged = df_merged[[c for c in col_order if c in df_merged.columns]]

    print("\n合并结果（前 10 行）:")
    # today_str = (date.today()).strftime("%Y%m%d")
    today_str = '20260610'
    df_merged.to_excel(f'iFinD同花顺股票日行情/行情序列{today_str}_{today_str}.xlsx', index=False)


    print("获取指数历史行情...")
    df_quotes_index = history_quotes(codes_index,indicators_index,col_rename_index)
    df_quotes_index['开始日累计涨跌'] = 0
    df_quotes_index['开始日累计涨跌幅'] = 0
    df_quotes_index['成交量(股)'] = df_quotes_index['成交量(股)'] * 100
    df_quotes_index['涨跌幅'] = df_quotes_index['涨跌幅'].round(2).astype(str) + "%"
    df_quotes_index['开盘点位'] = df_quotes_index['开盘点位'].round(2)
    df_quotes_index['最高点位'] = df_quotes_index['最高点位'].round(2)
    df_quotes_index['最低点位'] = df_quotes_index['最低点位'].round(2)
    df_quotes_index['收盘价'] = df_quotes_index['收盘价'].round(2)
    df_quotes_index['涨跌'] = df_quotes_index['涨跌'].round(2)

    df_quotes_index['成交量(股)'] = df_quotes_index['成交量(股)'].apply(lambda x: format(int(x), ',d') if pd.notna(x) else '')
    df_quotes_index['成交额(元,CNY)'] = df_quotes_index['成交额(元,CNY)'].apply(lambda x: format(int(x), 'd') if pd.notna(x) else '')


        # 按指定顺序排列列
    col_order_index = [
        '交易日期', '开盘点位', '最高点位',
        '最低点位', '收盘价', '涨跌', '涨跌幅', '开始日累计涨跌', '开始日累计涨跌幅',
        '成交量(股)', '成交额(元,CNY)'
    ]
    df_quotes_index = df_quotes_index[[c for c in col_order_index if c in df_quotes_index.columns]]
    print(f"  指数历史行情: {len(df_quotes_index)} 行")


    index_his_path = 'data/中证800(000906.SH)-历史价格.xlsx'
    df_index = pd.read_excel(index_his_path)
    df_with_new_row = pd.concat([df_quotes_index,df_index], ignore_index=True)
    df_with_new_row.to_excel(index_his_path, index=False) 

    return df_merged


if __name__ == '__main__':
    main()
