# coding=utf-8
# D:\Users\lxy\PycharmProjects\pythonProject2021\Myself
'''
Author:LXY
公众号：不辜负每一份热爱
date:2021/12/21 15:24
'''
import os
# 导入库
import time
import numpy as np
import pandas as pd
from pulp import *

# 将二维矩阵按照行展开为一维列表（list）
def flatten_1(b):
    return [y for x in b for y in x]

# 定义折现率成本
def discount(t):
    d = 1 / pow(1 + 0.08, t)
    return d
# print(discount(20))

# 定义最优化函数
def transportation_network(costfactor_dist, costsdist, power, steel, cement, storage_max):
    # start_time = time.time()

    # 建立问题
    Min_cost = LpProblem('Transportation', sense=LpMinimize)

    # 建立变量
    var1 = [[LpVariable(f'x{i}_{j}', lowBound=0, cat=LpInteger) for j in range(len(costsdist[0]))] for i in range(len(costsdist))]  # 任意节点对之间的输送量
    var2 = [[LpVariable(f'p{i}_{j}', lowBound=0, cat=LpInteger) for j in range(len(costsdist[0]))] for i in range(len(costsdist))]  # 任意节点对之间修建的管道数量

    var3 = [LpVariable(f'c{i}', lowBound=0, cat=LpInteger) for i in range(len(power)+len(steel)+len(cement))]  # 每个排放源需捕集量
    var4 = [LpVariable(f's{j}', lowBound=0, cat=LpInteger) for j in range(len(storage_max))]  # 每个封存地需封存量
    var5 = [LpVariable(f'w{j}', lowBound=0, cat=LpInteger) for j in range(len(storage_max))]  # 每个封存地需修建注入井数量

    var6 = [LpVariable(f'fd{i}', lowBound=0, cat=LpInteger) for i in range(len(power))]  # 每个电厂的发电小时数
    var7 = [LpVariable(f'sa{i}', lowBound=0, cat=LpInteger) for i in range(len(steel))]  # 每个钢铁厂的产量
    var8 = [LpVariable(f'ca{i}', lowBound=0, cat=LpInteger) for i in range(len(cement))]  # 每个水泥厂的产量
    # var9 = [LpVariable(f'cca{i}', lowBound=0, cat=LpInteger) for i in range(len(emission_max))]  # 每个煤化工厂的产量

    # 设定捕集环节参数，捕集+压缩资本成本
    power_unit_capture_capital = 156.25  # 电厂单位捕集，压缩改造资本成本20年周期；来源于2021年投产的锦界电厂CCUS项目，15万吨/年，1.5亿投资=1000元/吨=156.25美元/吨
    power_unit_capture = 52.0  # 电厂单位捕集，压缩运行成本52.0美元/吨，来源于NCC大论文

    steel_unit_capture_capital = 102  # 钢铁单位捕集，压缩改造资本成本，宝钢湛江5100万美元/50万吨=102美元/吨；来源于案例分析：D:\GisDATA\Steel
    steel_unit_capture = 18.56  # 钢铁捕集，压缩环节单位可变运营成本，123.26元/吨CO2（2016年不变价） = 18.56 美元/吨CO2（2016年人民币兑换美元6.64），（来源同上）

    cement_unit_capture_capital = 89.58  # 水泥捕集，压缩改造资本成本89.58；374元/吨=58.44美元/吨；来源论文:Assessing the value of retrofitting cement plants for carbon capture: A case study of a cement plant in Guangdong, China
    cement_unit_capture = 49.33  # 水泥单位捕集，压缩运行成本49.33；73.81元/吨=11.53美元/吨，（来源同上）

    # coal_chemical_unit_capture_capital = 61.7  # 煤化工单位捕集改造资本成本
    # coal_chemical_unit_capture = 23  # 煤化工单位捕集运行成本

    # 设定运输环节参数
    pipe_diameter = 8  # 管径8英寸
    unit_pipeline_capital = 58594  # 单位长度直径管道建设成本，国内天然气主干管道40英寸，平均1500万人民币/公里=58594美元/英寸·公里
    unit_transport_maintenance = 5940  # 单位长度管道维护成本，5940美元/千米，MIT数据2003年发表研究报告中数据（1998年标准？）3107美元/千米，2020年美国GDP20.955万亿美元/2003年GDP10.961万亿美元
    unit_transport = 0.144  # 单位运输成本0.144美元/吨·公里，参考论文中为0.144——也可尝试建立 单位运输成本矩阵 * 距离矩阵 = 单位运输成本距离矩阵

    # 设定封存环节参数
    oil_well_construction = 2941000  # 油井建设成本，2941000 美元，参考文献：国外一篇论文，欧洲荷兰？
    gas_well_construction = 2941000  # 气井建设成本，2941000 美元，
    coal_well_construction = 828000  # 煤井建设成本，828000 美元，
    dsf_well_construction = 3390500  # 咸水层井建设成本，3390500 美元，

    unit_storage = 10  # 单位封存成本10美元/吨，油田，气田，煤层注入成本！
    unit_storage_dsf = 15  # 单位封存成本15美元/吨，深部咸水层注入成本！

    # 收益相关参数
    oil_price = 61  # 油价61$/桶
    oil_rate = 0.25  # 石油置换率4t二氧化碳置换1t原油
    oil_revenue = oil_rate * 7.33 * oil_price   # 油田中封存1吨碳收益，一吨石油按照7桶原油计算，我国油品质差（重质油，高硫）

    gas_price = 559  # 天然气价
    gas_rate = 0.179  # 天然气置换率，二氧化碳置换天然气
    gas_revenue = gas_rate * gas_price  # 气田中封存1吨碳收益

    coalmethane_price = 559  # 煤层气价，二氧化碳置换煤层气
    coalmethane_rate = 0.065  # 煤层气置换率
    coalmethane_revenue = coalmethane_rate * coalmethane_price  # 煤田中封存1吨碳收益

    # 电厂相关参数
    capture_emission = 0.877  # 电厂单位碳排放因子0.877t/MWH，2020年建议系数
    capture_rate = 0.90  # 电厂捕集率，90%的入口烟气量

    # 规划期20年
    planning_time = 20

    '''各行业产品需求'''
    # 煤电供电量=发电量*0.95（供电损失0.05）,MWH
    electricity_supply = 3094736842  # 用电需求 net模型，2940000000 kwh, 发电需求=用电需求/0.95

    # 钢铁产能需求，参与计算的产能为10.05亿吨
    steel_supply = 900000000 * 0.9  # 钢铁产品需求，假设2050年国内钢铁需求8亿吨————依据IEA可持续发展情景预测，2050年全球钢铁需求约18-20.3亿，中国按照低值半数计算，刨除电炉炼钢占比10%贡献

    # 水泥产能需求，参与计算的产能为9.49亿吨
    cement_supply = 750000000  # 水泥产品需求，假设2050年国内水泥需求7.5亿吨————依据论文：“高长明： 2050年世界及中国水泥工业发展预测与展望”

    # 煤化工产能需求，产品种类复杂，难以计算总量，需依据实际情分产品类型去预测
    # coal_chemical_supply = 100000000

    '''各行业CCUS减排需求'''
    # 电力行业-煤电,吨
    power_emission_reductions = 1536000000  # net模型，2050年煤电减排量需求6.54-15.36亿吨，

    # 钢铁行业,吨
    steel_emission_reductions = 560000000  # net模型，2060年碳排放量2.7-5.6亿吨；中国二氧化碳捕集利用与封存 (CCUS) 年度报告 (2021)，2060年规模0.9-1.1亿吨

    # 水泥行业,吨
    cement_emission_reductions = 160000000  # net模型，2060年碳排放量0.3-1.6亿吨；中国二氧化碳捕集利用与封存 (CCUS) 年度报告 (2021)，2060年规模1.9-2.1亿吨

    # # 煤化工行业碳减排量
    # coal_chemical_emission_reductions = 47000000  # net模型，乙烯、甲醇、合成氨、电石合计最大年减排量，1.47吨，煤化工只是其中的部分

    # 总碳减排量
    # total_emission_reductions = power_emission_reductions + steel_emission_reductions + cement_emission_reductions + coal_chemical_emission_reductions
    total_emission_reductions = power_emission_reductions + steel_emission_reductions + cement_emission_reductions

    '''设置目标函数 '''
    ########################################################################################################################################################################
    Min_cost += lpSum(power_unit_capture_capital * var3[i] for i in range(0, 489)) + \
                lpSum(lpSum(power_unit_capture_capital * 0.04 * var3[i] * discount(t) for t in range(planning_time)) for i in range(0, 489)) + \
                lpSum(lpSum(power_unit_capture * var3[i] * discount(t) for t in range(planning_time)) for i in range(0, 489)) + \
                lpSum(steel_unit_capture_capital * var3[i] for i in range(489, 674)) + \
                lpSum(lpSum(steel_unit_capture_capital * 0.04 * var3[i] * discount(t) for t in range(planning_time)) for i in range(489, 674)) + \
                lpSum(lpSum(steel_unit_capture * var3[i] * discount(t) for t in range(planning_time)) for i in range(489, 674)) + \
                lpSum(cement_unit_capture_capital * var3[i] for i in range(674, 1229)) + \
                lpSum(lpSum(cement_unit_capture_capital * 0.04 * var3[i] * discount(t) for t in range(planning_time)) for i in range(674, 1229)) + \
                lpSum(lpSum(cement_unit_capture * var3[i] * discount(t) for t in range(planning_time)) for i in range(674, 1229)) + \
                lpDot(flatten_1(var2), unit_pipeline_capital * pipe_diameter * costfactor_dist.flatten()) + \
                lpDot(flatten_1(var2), unit_transport_maintenance * sum(discount(t) for t in range(planning_time)) * costsdist.flatten()) + \
                lpDot(flatten_1(var1), unit_transport * sum(discount(t) for t in range(planning_time)) * costsdist.flatten()) + \
                lpSum(oil_well_construction * var5[j] for j in range(0, 88)) + \
                lpSum(lpSum(oil_well_construction * 0.05 * var5[j] * discount(t) for t in range(planning_time)) for j in range(0, 88)) + \
                lpSum(gas_well_construction * var5[j] for j in range(88, 130)) + \
                lpSum(lpSum(gas_well_construction * 0.05 * var5[j] * discount(t) for t in range(planning_time)) for j in range(88, 130)) + \
                lpSum(coal_well_construction * var5[j] for j in range(130, 258)) + \
                lpSum(lpSum(coal_well_construction * 0.05 * var5[j] * discount(t) for t in range(planning_time)) for j in range(130, 258)) + \
                lpSum(dsf_well_construction * var5[j] for j in range(258, len(storage_max))) + \
                lpSum(lpSum(dsf_well_construction * 0.05 * var5[j] * discount(t) for t in range(planning_time)) for j in range(258, len(storage_max))) + \
                lpSum(lpSum(unit_storage * var4[j] * discount(t) for t in range(planning_time)) for j in range(0, 258)) + \
                lpSum(lpSum(unit_storage_dsf * var4[j] * discount(t) for t in range(planning_time)) for j in range(258, len(storage_max))) + \
                lpSum(lpSum(oil_revenue * var4[j] * discount(t) for t in range(planning_time)) for j in range(0, 88)) - \
                lpSum(lpSum(gas_revenue * var4[j] * discount(t) for t in range(planning_time)) for j in range(88, 130)) - \
                lpSum(lpSum(coalmethane_revenue * var4[j] * discount(t) for t in range(planning_time)) for j in range(130, 258))
    ########################################################################################################################################################################

    # 适合CCS改造的生产单元，产能约束-产量约束
    for i in range(489):  # 电厂发电时数，保证基本负荷或其他原因的运行时数下限，供电的上界
        Min_cost += lpSum(var6[i]) <= 4300 * 489  # 2019年平均发电4300h
        Min_cost += var6[i] <= 5500  # 可以更大至8000h
        Min_cost += var6[i] >= 1320  # 按照年330天，每天早中晚调峰共计4小时，机组必须参与调峰

    for i in range(489):  # 煤电发电总量约束，MW*H，全社会发电量 * 0.95（输电网损失） = 全社会用电需求，2060年数据比例
        Min_cost += lpSum(power[i] * var6[i] for i in range(489)) == electricity_supply  # net 模型结果，2.5万亿kwh

    for i in range(185):  # 钢铁产能约束，参与计算的产能为10.48亿吨，2050年国内钢铁需求9亿吨
        Min_cost += lpSum(var7[i] for i in range(185)) == steel_supply  # 9*0.9=粗钢产量
        Min_cost += var7[i] <= steel[i]  # 生产能力小于其实际的产能

    for i in range(555):  # 水泥产能约束，参与计算的产能为9.49亿吨，假设2050年国内水泥需求7.5亿吨
        Min_cost += lpSum(var8[i] for i in range(555)) == cement_supply  # 6亿吨
        Min_cost += var8[i] <= cement[i]  # 生产能力小于其实际的产能

    # for i in range(70):  # 煤化工产能约束，参与计算的产能为2亿吨，假设2050年国内煤化工需求1亿吨
    #     Min_cost += lpSum(var9[i] for i in range(70)) == coal_chemical_supply  # 1亿吨


    # 排放量约束
    for i in range(489):  # 电厂可捕集量 < 每个电厂装机容量 * 相应发电小时数 * 排放量因子 * 捕集率90%
        Min_cost += var3[i] <= power[i] * var6[i] * capture_emission * capture_rate

    for i in range(489, 674):  # 钢铁厂可捕集量 < 钢铁厂产量 * 吨排放因子 * CCS可捕集因子 * 捕集率90% = 粗钢产量 * 1.94 * 0.60 * 0.90 ：吨粗钢排放因子：钢铁工业二氧化碳排放计算方法实例研究
        Min_cost += var3[i] <= var7[i-489] * 1.94 * 0.60 * 0.90

    for i in range(674, 1229):  # 水泥厂可捕集量 < 水泥厂产能 * 吨碳排放因子 * CCS可捕集因子 * 捕集率90% = 水泥产能 * 0.6166 * 0.92 * 0.90
        Min_cost += var3[i] <= var8[i-674] * 0.6166 * 0.92 * 0.90  # 吨水泥碳排放因子0.6166：https://new.qq.com/omn/20210615/20210615A093T700.html

    # for i in range(1650,1720):  # 煤化工厂可捕集量 < 煤化工厂产能 * 吨排放因子 * CCS可捕集因子 * 捕集率90% = 各种化工产品产能 * 0.6166 * 0.92 * 0.90
    #     Min_cost += var3[i] <= var9[i-1650] * 0.6166 * 0.92 * 0.90


    # 管道运输约束
    for i in range(len(costsdist)):  # 任意节点之间的管道数量与管道运输量的关系
        for j in range(len(costsdist[0])):
            Min_cost += 1130000 * var2[i][j] >= var1[i][j]  # 管径与流量的关系


    # 封存量约束
    # 油井注入约束
    for j in range(0, 88):
        Min_cost += 20 * var4[j] <= storage_max[j]  # 每个封存地20年总的封存量 < 总地质可封存量
        Min_cost += 20000 * var5[j] >= var4[j]  # 注入井数量 * 单井注入量 > 需封存量

    # 气井注入约束
    for j in range(88, 130):
        Min_cost += 20 * var4[j] <= storage_max[j]  # 每个封存地20年总的封存量 < 总地质可封存量
        Min_cost += 20000 * var5[j] >= var4[j]  # 注入井数量 * 单井注入量 > 需封存量

    # 煤层气井注入约束
    for j in range(130, 258):
        Min_cost += 20 * var4[j] <= storage_max[j]  # 每个封存地20年总的封存量 < 总地质可封存量
        Min_cost += 20000 * var5[j] >= var4[j]  # 注入井数量 * 单井注入量 > 需封存量

    # 咸水层井注入约束
    for j in range(258, len(storage_max)):
        Min_cost += 20 * var4[j] <= storage_max[j]  # 每个封存地20年总的封存量 < 总地质可封存量
        Min_cost += 100000 * var5[j] >= var4[j]  # 注入井数量 * 单井注入量 > 需封存量


    # 运输平衡约束
    for i in range(0, 1229):  # 排放点源平衡关系
        Min_cost += lpSum([var1[i][j] for j in range(len(costsdist[0]))]) - lpSum([var1[j][i] for j in range(len(costsdist[0]))]) == var3[i]

    for i in range(1229, 1658):  # 封存地汇平衡关系
        Min_cost += lpSum([var1[j][i] for j in range(len(costsdist[0]))]) - lpSum([var1[i][j] for j in range(len(costsdist[0]))]) == var4[i - 1229]


    # 减排量约束
    # 煤电减排
    Min_cost += lpSum(var3[i] for i in range(0, 489)) == power_emission_reductions  # 煤电年减排量

    # 钢铁减排
    Min_cost += lpSum(var3[i] for i in range(489, 674)) == steel_emission_reductions  # 钢铁年减排量

    # 水泥减排
    Min_cost += lpSum(var3[i] for i in range(674, 1229)) == cement_emission_reductions  # 水泥年减排量

    # 年减排总量，排放量，封存量关系，最大可捕集量为22.22亿吨=2225250000吨
    Min_cost += lpSum(var3[i] for i in range(0, 1229)) == lpSum(var4[j] for j in range(len(storage_max))) == total_emission_reductions  # 年10.6亿吨

    # 其它非负限制，在初始决策变量定义中已有

    # 模型求解，设定求解精度
    # Min_cost.solve(GUROBI_CMD(options=[('TimeLimit', '1000')]))
    Min_cost.solve(GUROBI_CMD(options=[('MIPGap', '0.001')]))

    print('求解状态：', LpStatus[Min_cost.status])
    # print("用时：", time.time() - start_time, "s")

    return {'objective': value(Min_cost.objective),
            'transport_capacity': [[value(var1[i][j]) for j in range(len(costsdist[0]))] for i in range(len(costsdist))],
            'pipeline_number': [[value(var2[i][j]) for j in range(len(costsdist[0]))] for i in range(len(costsdist))],
            'power_source_capture': [value(var3[i]) for i in range(len(power))],
            'steel_source_capture': [value(var3[i]) for i in range(len(power), len(power)+len(steel))],
            'cement_source_capture': [value(var3[i]) for i in range(len(power)+len(steel), len(power)+len(steel)+len(cement))],
            'sink_storage': [value(var4[j]) for j in range(len(storage_max))],
            'well_number': [value(var5[j]) for j in range(len(storage_max))],
            'capital_capture': value(
                lpSum(power_unit_capture_capital * var3[i] for i in range(0, 489)) +
                lpSum(steel_unit_capture_capital * var3[i] for i in range(489, 674)) +
                lpSum(cement_unit_capture_capital * var3[i] for i in range(674, 1229))),
            'maintenance_capture': value(
                lpSum(lpSum(power_unit_capture_capital * 0.04 * var3[i] * discount(t) for t in range(planning_time)) for i in range(0, 489)) +
                lpSum(lpSum(steel_unit_capture_capital * 0.04 * var3[i] * discount(t) for t in range(planning_time)) for i in range(489, 674)) +
                lpSum(lpSum(cement_unit_capture_capital * 0.04 * var3[i] * discount(t) for t in range(planning_time)) for i in range(674, 1229))),
            'operating_capture': value(
                lpSum(lpSum(power_unit_capture * var3[i] * discount(t) for t in range(planning_time)) for i in range(0, 489)) +
                lpSum(lpSum(steel_unit_capture * var3[i] * discount(t) for t in range(planning_time)) for i in range(489, 674)) +
                lpSum(lpSum(cement_unit_capture * var3[i] * discount(t) for t in range(planning_time)) for i in range(674, 1229))),
            'capital_transport': value(lpDot(flatten_1(var2), unit_pipeline_capital * pipe_diameter * costfactor_dist.flatten())),
            'maintenance_transport': value(lpDot(flatten_1(var2), unit_transport_maintenance * sum(discount(t) for t in range(planning_time)) * costsdist.flatten())),
            'operating_transport': value(lpDot(flatten_1(var1), unit_transport * sum(discount(t) for t in range(planning_time)) * costsdist.flatten())),
            'capital_storage': value(
                lpSum(oil_well_construction * var5[j] for j in range(0, 88)) +
                lpSum(gas_well_construction * var5[j] for j in range(88, 130)) +
                lpSum(coal_well_construction * var5[j] for j in range(130, 258)) +
                lpSum(dsf_well_construction * var5[j] for j in range(258, len(storage_max)))),
            'maintenance_storage': value(
                lpSum(lpSum(oil_well_construction * 0.05 * var5[j] * discount(t) for t in range(planning_time)) for j in range(0, 88)) +
                lpSum(lpSum(gas_well_construction * 0.05 * var5[j] * discount(t) for t in range(planning_time)) for j in range(88, 130)) +
                lpSum(lpSum(coal_well_construction * 0.05 * var5[j] * discount(t) for t in range(planning_time)) for j in range(130, 258)) +
                lpSum(lpSum(dsf_well_construction * 0.05 * var5[j] * discount(t) for t in range(planning_time)) for j in range(258, len(storage_max)))),
            'operating_storage': value(
                lpSum(lpSum(unit_storage * var4[j] * discount(t) for t in range(planning_time)) for j in range(0, 258)) +
                lpSum(lpSum(unit_storage_dsf * var4[j] * discount(t) for t in range(planning_time)) for j in range(258, len(storage_max)))),
            'revenue_storage': value(
                lpSum(lpSum(oil_revenue * var4[j] * discount(t) for t in range(planning_time)) for j in range(0, 88)) +
                lpSum(lpSum(gas_revenue * var4[j] * discount(t) for t in range(planning_time)) for j in range(88, 130)) +
                lpSum(lpSum(coalmethane_revenue * var4[j] * discount(t) for t in range(planning_time)) for j in range(130, 258))),
            'power_generation_capacity': [value(var6[i]) for i in range(len(power))],
            'steel_production':[value(var7[i]) for i in range(len(steel))],
            'cement_production':[value(var8[i]) for i in range(len(cement))],
            'power_emission': value(lpSum(power[i] * var6[i] * capture_emission for i in range(len(power)))),
            'steel_emission': value(lpSum(var7[i] * 2.03 for i in range(len(steel)))),
            'cement_emission': value(lpSum(var8[i] * 0.6166 for i in range(len(cement))))}


if __name__ == '__main__':
    # 导入理论欧式距离矩阵
    dist = pd.read_csv('潜在路径矩阵.csv', header=None)
    Dist = np.array(dist)

    # 成本因子距离矩阵
    costfactor_dist = pd.read_csv('潜在成本因子路径矩阵.csv', header=None)
    costfactor_Dist = np.array(costfactor_dist)

    # 排放源排放量数据
    table = pd.read_csv('CHINA.csv')
    Emission = table['capturing_storage'].dropna(axis=0, how='all')  # 删除所有元素均为空的行或列
    Emission = np.array(Emission)

    Province = table['省区']  # 删除所有元素均为空的行或列
    Province = np.array(Province)

    Region = table['地区']  # 删除所有元素均为空的行或列
    Region = np.array(Region)

    # 煤电排放源装机容量，省区，地区
    Power = Emission[0:489]
    Province_power = Province[0:489]
    Region_power = Region[0:489]

    # 钢铁排放源产能，省区，地区
    Steel = Emission[489:674]
    Province_steel = Province[489:674]
    Region_steel = Region[489:674]

    # 水泥排放源产能，省区，地区
    Cement = Emission[674:1229]
    Province_cement = Province[674:1229]
    Region_cement = Region[674:1229]

    # 封存量数据
    Capacity = table['capturing_storage'].dropna(axis=0, how='all')  # 删除所有元素均为空行或列
    Capacity = np.array(Capacity)
    Reservoir = Capacity[1229:1658]

    # 封存地省区，地区，类型
    Province1 = table['省区']  # 删除所有元素均为空的行或列
    Province1 = np.array(Province1)
    Province1 = Province1[1229:1658]

    Region1 = table['地区']  # 删除所有元素均为空的行或列
    Region1 = np.array(Region1)
    Region1 = Region1[1229:1658]

    Type1 = table['类型']  # 删除所有元素均为空的行或列
    Type1 = np.array(Type1)
    Type1 = Type1[1229:1658]

    # 调用定义的函数求解
    res = transportation_network(costfactor_Dist, Dist, Power, Steel, Cement, Reservoir)

    # 输出优化结果
    # print(f'最小总成本: {res["objective"]}')

    # 求解优化结果导出至excel
    df = pd.DataFrame(res['transport_capacity'], index=np.arange(1658), columns=np.arange(1658))
    df = df.replace(0, np.nan)
    df.to_excel("运输量匹配.xlsx")

    df1 = pd.DataFrame(res['pipeline_number'], index=np.arange(1658), columns=np.arange(1658))
    df1 = df1.replace(0, np.nan)
    df1.to_excel("管道数量匹配.xlsx")

    Two = np.column_stack((res['sink_storage'], res['well_number'], Province1, Region1, Type1))
    df3 = pd.DataFrame(Two, index=np.arange(429), columns=['封存量', '注入井数量', '省区', '地区', '封存地类型'])
    df3.index.name = '封存地序号'
    df3 = df3.replace(0, np.nan)
    df3.to_excel("封存_注入井.xlsx")

    # 导出生产,捕集数据
    # 电力
    Three = np.column_stack((Power, res['power_generation_capacity'], res['power_source_capture'], Province_power, Region_power))
    df5 = pd.DataFrame(Three, index=np.arange(489), columns=['装机容量', '发电时数', '捕集量', '省区', '地区'])
    df5.index.name = '电厂序号'
    # df5 = df5.replace(0, np.nan)
    df5.to_excel("发电_捕集.xlsx")

    # 钢铁
    Four = np.column_stack((Steel, res['steel_production'], res['steel_source_capture'], Province_steel, Region_steel))
    df51 = pd.DataFrame(Four, index=np.arange(185), columns=['设计产能', '产量', '捕集量', '省区', '地区'])
    df51.index.name = '钢铁厂序号'
    # df51 = df51.replace(0, np.nan)
    df51.to_excel("钢铁生产_捕集.xlsx")

    # 水泥
    Five = np.column_stack((Cement, res['cement_production'], res['cement_source_capture'], Province_cement, Region_cement))
    df52 = pd.DataFrame(Five, index=np.arange(555), columns=['设计产能', '产量', '捕集量', '省区', '地区'])
    df52.index.name = '水泥厂序号'
    # df52 = df52.replace(0, np.nan)
    df52.to_excel("水泥生产_捕集.xlsx")

    # 输出成本总表
    df6 = pd.DataFrame([[res["objective"]/100000000],
                        [res["capital_capture"]/100000000, res["maintenance_capture"]/100000000, res["operating_capture"]/100000000],
                        [res["capital_transport"]/100000000, res["maintenance_transport"]/100000000, res["operating_transport"]/100000000],
                        [res["capital_storage"]/100000000, res["maintenance_storage"]/100000000, res["operating_storage"]/100000000],
                        [res["revenue_storage"]/100000000],
                        [res['power_emission']/100000000],
                        [res['steel_emission']/100000000],
                        [res['cement_emission']/100000000]],
                       index=['最小净现值总成本/亿美元', '捕集环节', '运输环节', '封存环节', '封存收益', '煤电排放量/亿吨','钢铁排放量/亿吨','水泥排放量/亿吨'],
                       columns=['资本成本', '维护成本', '运行成本'])
    df6.index.name = '花费项目'
    df6.round(2).to_excel("花费成本.xlsx")

# 结束后调用下一个脚本代码
str='python D:/pythonProject2021/Myself/三大部门陆/Extraction_together.py'  # python命令 + 脚本路径名
p = os.system(str)
print(p)  # 打印执行结果 0表示 success ， 1表示 fail
