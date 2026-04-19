"""
2026 MathorCup D题 - 问题2 子问题2：以总运输成本最低为目标
多车型（车型1+车型2）3D装箱优化
算法: 极值点贪心 + 成本导向车型选择(优先低成本绝对值+车型混合)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import sys
import warnings
warnings.filterwarnings('ignore')

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, errors='replace')


# ==================== 数据定义 ====================

class Vehicle:
    def __init__(self, vtype_id, length, width, height, max_weight, cost, name=''):
        self.vtype_id = vtype_id
        self.length, self.width, self.height = length, width, height
        self.max_weight = max_weight
        self.cost = cost
        self.volume = length * width * height
        self.name = name

class Cargo:
    def __init__(self, cargo_id, cargo_type, length, width, height, weight, quantity):
        self.cargo_id = cargo_id
        self.cargo_type = cargo_type
        self.length, self.width, self.height = length, width, height
        self.weight = weight
        self.quantity = quantity
        self.volume = length * width * height

    def get_orientations(self):
        if self.cargo_type == 'directional':
            # 定向件: 仅一种摆放姿态(不可旋转)
            return [(self.length, self.width, self.height)]
        if self.cargo_type == 'fragile':
            # 易碎件: 底面必须贴合支撑面, 高度方向固定, 仅允许绕z轴旋转
            return [(self.length, self.width, self.height),
                    (self.width, self.length, self.height)]
        dims = [self.length, self.width, self.height]
        orients = set()
        for i in range(3):
            for j in range(3):
                if j == i: continue
                k = 3 - i - j
                orients.add((dims[i], dims[j], dims[k]))
        return list(orients)

VEHICLES_PROBLEM = [
    Vehicle(1, 420, 210, 220, 6000, 450, '车型1(轻型)'),
    Vehicle(2, 680, 245, 250, 10000, 700, '车型2(中型)'),
]

CARGOS = [
    Cargo("G1", "standard",    60, 40, 30, 12, 800),
    Cargo("G2", "standard",    50, 35, 25,  8, 1000),
    Cargo("G3", "fragile",     70, 50, 40, 15, 300),
    Cargo("G4", "directional", 80, 60, 50, 25, 400),
    Cargo("G5", "directional", 40, 40, 60, 18, 500),
]

MAX_PRESSURE = 500
CLEARANCE = 3


# ==================== 验证数据集 ====================

# 从timu.md附件提取的验证车型（尺寸取范围中值, 米转厘米）
VALIDATION_VEHICLES = [
    Vehicle(101, 585, 235, 239, 8000, 362, '单节柜'),
    Vehicle(102, 1200, 235, 239, 8000, 200, '集装箱'),
    Vehicle(103, 1200, 235, 269, 8000, 390, '超高柜'),
    Vehicle(104, 405, 185, 182, 6000, 280, '4.2米箱货'),
    Vehicle(105, 595, 195, 190, 6000, 450, '6.2米箱货'),
    Vehicle(106, 670, 240, 220, 8000, 500, '6.8米箱货'),
    Vehicle(107, 945, 240, 220, 10000, 650, '9.6米箱货'),
    Vehicle(108, 1685, 240, 220, 15000, 1100, '17米箱货'),
]

def load_validation_data(filepath='附件2：验证数据集.xlsx'):
    """加载附件2验证数据集 — 成品油箱装尺寸(货物数据)"""
    try:
        import pandas as pd
        df = pd.read_excel(filepath, skiprows=1)
        cargos = []
        for _, row in df.iterrows():
            try:
                name = str(row.iloc[0]).strip() if len(row) > 0 else ''
                if not name or '长（mm）' in name:
                    continue
                # 取仓库测量的中值
                import re
                def parse_col(s):
                    s = str(s).strip()
                    if s == 'nan' or not s:
                        return None
                    nums = re.findall(r'[\d.]+', s)
                    if not nums:
                        return None
                    vals = [float(n) for n in nums]
                    return sum(vals) / len(vals)
                l = parse_col(row.iloc[2]) if len(row) > 2 else None
                w = parse_col(row.iloc[4]) if len(row) > 4 else None
                h = parse_col(row.iloc[6]) if len(row) > 6 else None
                if l and w and h:
                    cargos.append({'name': name, 'length': int(l), 'width': int(w), 'height': int(h)})
            except Exception:
                continue
        return cargos
    except Exception as e:
        print(f"  Note: Could not load validation cargo data: {e}")
        return []


def test_with_validation_vehicles():
    """用验证数据集车型测试算法泛化性(子问题2: 最低成本)"""
    print("\n" + "=" * 60)
    print("Validation Dataset Testing — Subproblem 2 (Min Cost)")
    print("=" * 60)

    # 用较小货物集测试(每种货物取50件, 加速验证)
    test_cargo = []
    for c in CARGOS:
        for _ in range(min(50, c.quantity)):
            test_cargo.append(c)

    def sk(c):
        tp = {'directional': 0, 'fragile': 1, 'standard': 2}[c.cargo_type]
        return (tp, -c.volume, -c.weight)
    test_cargo.sort(key=sk)

    results = []
    for vv in VALIDATION_VEHICLES:
        # 用单一车型装满所有测试货物
        packers_all = []
        for item in list(test_cargo):
            placed_flag = False
            for p in packers_all:
                if p.try_place(item):
                    placed_flag = True
                    break
            if not placed_flag:
                np2 = BinPacker(vv)
                if np2.try_place(item):
                    packers_all.append(np2)

        n_vehicles = len(packers_all)
        total_items = sum(len(p.items) for p in packers_all)
        avg_space = np.mean([p.space_util() for p in packers_all]) if packers_all else 0
        avg_weight = np.mean([p.weight_util() for p in packers_all]) if packers_all else 0
        total_cost = n_vehicles * vv.cost

        results.append({
            'name': vv.name,
            'volume': vv.volume,
            'cost_per_trip': vv.cost,
            'n_vehicles': n_vehicles,
            'total_cost': total_cost,
            'total_items': total_items,
            'avg_space': avg_space,
            'avg_weight': avg_weight,
        })
        print(f"  {vv.name}: {n_vehicles} vehicles, {total_items}/{len(test_cargo)} items, "
              f"cost={total_cost} yuan, avg_space={avg_space:.1f}%")

    # === Matplotlib charts ===
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Subproblem 2: Validation Vehicle Test (Minimize Cost)', fontsize=14, fontweight='bold')

    names_short = [r['name'][:6] for r in results]
    x = np.arange(len(results))

    # Chart 1: Vehicle count
    ax = axes[0, 0]
    bars = ax.bar(x, [r['n_vehicles'] for r in results], color='#4CAF50')
    ax.set_xticks(x); ax.set_xticklabels(names_short, rotation=45, ha='right')
    ax.set_ylabel('Number of Vehicles'); ax.set_title('Vehicles Needed (all cargo types)')
    for b, v in zip(bars, [r['n_vehicles'] for r in results]):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.1, str(v), ha='center', fontsize=8)

    # Chart 2: Total cost
    ax = axes[0, 1]
    bars = ax.bar(x, [r['total_cost'] for r in results], color='#FF9800')
    ax.set_xticks(x); ax.set_xticklabels(names_short, rotation=45, ha='right')
    ax.set_ylabel('Total Cost (Yuan)'); ax.set_title('Total Transportation Cost')
    for b, v in zip(bars, [r['total_cost'] for r in results]):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+5, str(v), ha='center', fontsize=8)

    # Chart 3: Space utilization
    ax = axes[1, 0]
    bars = ax.bar(x, [r['avg_space'] for r in results], color='#2196F3')
    ax.set_xticks(x); ax.set_xticklabels(names_short, rotation=45, ha='right')
    ax.set_ylabel('Avg Space Utilization (%)'); ax.set_title('Average Space Utilization per Vehicle')
    for b, v in zip(bars, [r['avg_space'] for r in results]):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.2, f'{v:.1f}%', ha='center', fontsize=8)

    # Chart 4: Cost efficiency (cost per item)
    ax = axes[1, 1]
    cost_per_item = [r['total_cost'] / max(r['total_items'], 1) for r in results]
    bars = ax.bar(x, cost_per_item, color='#9C27B0')
    ax.set_xticks(x); ax.set_xticklabels(names_short, rotation=45, ha='right')
    ax.set_ylabel('Cost per Item (Yuan)'); ax.set_title('Transportation Cost per Item')
    for b, v in zip(bars, cost_per_item):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.02, f'{v:.1f}', ha='center', fontsize=8)

    plt.tight_layout()
    plt.savefig('subproblem2_validation.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Validation chart saved: subproblem2_validation.png")

    return results


# ==================== 3D装箱器 ====================

class BinPacker:
    def __init__(self, vehicle):
        self.v = vehicle
        self.items = []
        self.total_weight = 0
        self.eps = [(0, 0, 0)]

    def try_place(self, cargo):
        for orient in cargo.get_orientations():
            il, iw, ih = orient
            for i in range(len(self.eps)):
                ex, ey, ez = self.eps[i]
                if self._ok(ex, ey, ez, il, iw, ih, cargo):
                    self.items.append((ex, ey, ez, il, iw, ih, cargo.cargo_id, cargo.cargo_type, cargo.weight))
                    self.total_weight += cargo.weight
                    self.eps.pop(i)
                    self.eps.append((ex+il, ey, ez))
                    self.eps.append((ex, ey+iw, ez))
                    self.eps.append((ex, ey, ez+ih))
                    self._clean_eps()
                    return True
        return False

    def _ok(self, x, y, z, l, w, h, cargo):
        v = self.v
        if x+l > v.length or y+w > v.width or z+h > v.height - CLEARANCE:
            return False
        if self.total_weight + cargo.weight > v.max_weight:
            return False
        for (ix, iy, iz, il, iw, ih, cid, itype, iwt) in self.items:
            if x < ix+il and x+l > ix and y < iy+iw and y+w > iy and z < iz+ih and z+h > iz:
                return False
        if z > 0:
            supp = 0
            area = l * w
            for (ix, iy, iz, il, iw, ih, cid, itype, iwt) in self.items:
                if iz + ih == z:
                    ox = max(0, min(x+l, ix+il) - max(x, ix))
                    oy = max(0, min(y+w, iy+iw) - max(y, iy))
                    supp += ox * oy
            if supp < 0.6 * area:
                return False
            # 承重约束: 下层货物承重上限 500 kg/m^2
            # 使用下层货物的完整底面积计算压强, 需累计所有堆叠在上方的重量
            new_top = z + h
            for (ix, iy, iz, il, iw, ih, cid, itype, iwt) in self.items:
                bottom_z = iz + ih
                if bottom_z == z:
                    ox = max(0, min(x+l, ix+il) - max(x, ix))
                    oy = max(0, min(y+w, iy+iw) - max(y, iy))
                    if ox > 0 and oy > 0:
                        total_above = cargo.weight
                        for (jx, jy, jz, jl, jw, jh, _, _, jwt) in self.items:
                            if jz == new_top:
                                jox = max(0, min(jx+jl, x+l) - max(jx, x))
                                joy = max(0, min(jy+jw, y+w) - max(jy, y))
                                if jox > 0 and joy > 0:
                                    total_above += jwt
                        lower_base_area = (il / 100.0) * (iw / 100.0)
                        if lower_base_area > 0 and total_above / lower_base_area > MAX_PRESSURE:
                            return False
            # 易碎件: 不能有东西叠在易碎件上
            for (ix, iy, iz, il, iw, ih, cid, itype, iwt) in self.items:
                if itype == 'fragile' and iz + ih == z:
                    ox = max(0, min(x+l, ix+il) - max(x, ix))
                    oy = max(0, min(y+w, iy+iw) - max(y, iy))
                    if ox > 0 and oy > 0:
                        return False
            # 易碎件: 只能放地面或标准件顶面(完全贴合)
            if cargo.cargo_type == 'fragile':
                has_support = False
                for (ix, iy, iz, il, iw, ih, cid, itype, iwt) in self.items:
                    if itype == 'standard' and iz + ih == z:
                        ox = max(0, min(x+l, ix+il) - max(x, ix))
                        oy = max(0, min(y+w, iy+iw) - max(y, iy))
                        if ox * oy >= 0.95 * area:
                            has_support = True
                            break
                if not has_support:
                    return False
            # 定向件堆叠: 重心在下层投影内
            if cargo.cargo_type == 'directional':
                cx, cy = x + l/2.0, y + w/2.0
                ok_cog = False
                for (ix, iy, iz, il, iw, ih, cid, itype, iwt) in self.items:
                    if iz + ih == z:
                        if ix <= cx <= ix+il and iy <= cy <= iy+iw:
                            ok_cog = True
                            break
                if not ok_cog:
                    return False
        return True

    def _clean_eps(self):
        valid = []
        for ep in self.eps:
            inside = False
            if ep[0] > self.v.length or ep[1] > self.v.width or ep[2] > self.v.height - CLEARANCE:
                inside = True
            if not inside:
                for (ix, iy, iz, il, iw, ih, _, _, _) in self.items:
                    if ix <= ep[0] < ix+il and iy <= ep[1] < iy+iw and iz <= ep[2] < iz+ih:
                        inside = True; break
            if not inside: valid.append(ep)
        self.eps = list(set(valid))
        self.eps.sort(key=lambda p: (p[2], p[0], p[1]))

    def space_util(self):
        return sum(i[3]*i[4]*i[5] for i in self.items) / self.v.volume * 100
    def weight_util(self):
        return self.total_weight / self.v.max_weight * 100


# ==================== 求解算法 ====================

def solve_with_vehicle_set(vehicles_to_use, cargo_list):
    packers, vtypes = [], []
    for item in cargo_list:
        placed = False
        for packer in packers:
            if packer.try_place(item):
                placed = True; break
        if not placed:
            for nv in vehicles_to_use:
                np2 = BinPacker(nv)
                if np2.try_place(item):
                    packers.append(np2); vtypes.append(nv.vtype_id); placed = True; break
            if not placed:
                print(f"  WARNING: cannot place {item.cargo_id}")
    return packers, vtypes


def solve():
    """
    子问题2: 最小化总运输成本
    策略: 成本导向 — 优先低成本绝对值车型, 混合使用
    核心差异: 子问题1优先大容积(车型2), 子问题2优先低成本绝对值(车型1)
              并尝试多种组合: 全车型1, 车型1->车型2, 车型2->车型1
    取成本最低的方案
    """
    print("=" * 60)
    print("子问题2: 以总运输成本最低为目标")
    print("=" * 60)

    all_items = []
    for c in CARGOS:
        for _ in range(c.quantity):
            all_items.append(c)

    def sk(c):
        tp = {'directional': 0, 'fragile': 1, 'standard': 2}[c.cargo_type]
        return (tp, -c.volume, -c.weight)
    all_items.sort(key=sk)

    v1, v2 = VEHICLES_PROBLEM[0], VEHICLES_PROBLEM[1]

    # 多种成本优化策略
    strategies = [
        ([v1, v2], "车型1优先(低成本绝对值450元)"),
        ([v2, v1], "车型2优先(高容积效率)"),
        ([v1], "全车型1"),
        ([v2], "全车型2"),
    ]

    best_packer = None
    best_vtypes = None
    best_cost = float('inf')
    best_label = ''

    for veh_order, label in strategies:
        print(f"\n  策略: {label}")
        pk, vt = solve_with_vehicle_set(veh_order, list(all_items))
        cost = sum(VEHICLES_PROBLEM[v-1].cost if v <= 2 else 500 for v in vt)
        print(f"    结果: {len(pk)} 辆车, 成本={cost} 元")
        if cost < best_cost:
            best_cost = cost
            best_packer = pk
            best_vtypes = vt
            best_label = label

    print(f"\n  最优策略: {best_label}, 成本={best_cost} 元")
    return best_packer, best_vtypes


# ==================== 结果输出 ====================

def print_results(packers, vtypes):
    total_vehicles = len(packers)
    total_cost = 0
    total_items = 0
    cargo_counts = {c.cargo_id: 0 for c in CARGOS}
    vtype_counts = {}

    for i, (pk, vt) in enumerate(zip(packers, vtypes)):
        vtype_counts[vt] = vtype_counts.get(vt, 0) + 1
        n = len(pk.items)
        total_items += n
        total_cost += VEHICLES_PROBLEM[vt-1].cost if vt <= 2 else 500
        for it in pk.items:
            cargo_counts[it[6]] += 1
        print(f"  Vehicle {i+1} (Type {vt}): {n} items, Space={pk.space_util():.1f}%, Weight={pk.weight_util():.1f}%")

    print(f"\nSummary:")
    print(f"  Total vehicles: {total_vehicles}")
    for vt in sorted(vtype_counts.keys()):
        print(f"  Type {vt}: {vtype_counts[vt]}")
    print(f"  Total cost: {total_cost} Yuan")
    print(f"  Total items loaded: {total_items}")
    for cid, cnt in cargo_counts.items():
        tot = next(c.quantity for c in CARGOS if c.cargo_id == cid)
        print(f"    {cid}: {cnt}/{tot} ({cnt/tot*100:.1f}%)")

    return {
        'total_vehicles': total_vehicles, 'vtype_counts': vtype_counts,
        'total_cost': total_cost, 'total_items': total_items, 'cargo_counts': cargo_counts,
        'packers': packers, 'vtypes': vtypes,
    }


# ==================== 可视化 ====================

def draw_vehicle(packer, vtype, idx, save=None):
    fig = plt.figure(figsize=(14, 8))
    ax = fig.add_subplot(111, projection='3d')
    v = packer.v
    cmap = {'G1': '#4CAF50', 'G2': '#2196F3', 'G3': '#FF9800', 'G4': '#9C27B0', 'G5': '#F44336'}
    for (x, y, z, l, w, h, cid, ctype, wt) in packer.items:
        col = cmap.get(cid, '#888888')
        verts = [[x,y,z],[x+l,y,z],[x+l,y+w,z],[x,y+w,z],
                 [x,y,z+h],[x+l,y,z+h],[x+l,y+w,z+h],[x,y+w,z+h]]
        faces = [[verts[0],verts[1],verts[5],verts[4]],[verts[2],verts[3],verts[7],verts[6]],
                 [verts[0],verts[3],verts[7],verts[4]],[verts[1],verts[2],verts[6],verts[5]],
                 [verts[0],verts[1],verts[2],verts[3]],[verts[4],verts[5],verts[6],verts[7]]]
        ax.add_collection3d(Poly3DCollection(faces, alpha=0.7, facecolor=col, edgecolor='white', linewidth=0.3))
    ax.set_xlim([0, v.length]); ax.set_ylim([0, v.width]); ax.set_zlim([0, v.height])
    ax.set_xlabel('Length (cm)'); ax.set_ylabel('Width (cm)'); ax.set_zlabel('Height (cm)')
    ax.set_title(f'Vehicle {idx+1} (Type {vtype}) | Space: {packer.space_util():.1f}%, Weight: {packer.weight_util():.1f}%, Items: {len(packer.items)}')
    ax.legend(handles=[mpatches.Patch(color=c, label=k) for k, c in cmap.items()], loc='upper left', fontsize=8)
    plt.tight_layout()
    if save: plt.savefig(save, dpi=100, bbox_inches='tight')
    plt.close()


def draw_summary(summary, save=None):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Subproblem 2: Minimize Total Cost', fontsize=14, fontweight='bold')
    ax = axes[0]
    cats = ['Total'] + [f'Type {k}' for k in sorted(summary['vtype_counts'].keys())]
    vals = [summary['total_vehicles']] + [summary['vtype_counts'][k] for k in sorted(summary['vtype_counts'].keys())]
    colors = ['#4CAF50'] + ['#2196F3', '#FF9800', '#9C27B0'][:len(vals)-1]
    bars = ax.bar(cats, vals, color=colors)
    ax.set_ylabel('Count'); ax.set_title('Vehicle Usage')
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.2, str(v), ha='center', fontweight='bold')
    ax = axes[1]
    ax.bar(['Total Cost'], [summary['total_cost']], color=['#9C27B0'])
    ax.set_ylabel('Yuan'); ax.set_title('Total Transportation Cost')
    ax = axes[2]
    avg_su = np.mean([p.space_util() for p in summary['packers']])
    avg_wu = np.mean([p.weight_util() for p in summary['packers']])
    ax.bar(['Avg Space Util.', 'Avg Weight Util.'], [avg_su, avg_wu], color=['#4CAF50', '#FF9800'])
    ax.set_ylabel('Utilization (%)'); ax.set_title('Average Utilization')
    plt.tight_layout()
    if save: plt.savefig(save, dpi=150, bbox_inches='tight')
    plt.close()


def draw_comparison_with_sub1(s1_summary, s2_summary, save=None):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Problem 2: Subproblem 1 vs Subproblem 2 Comparison', fontsize=14, fontweight='bold')
    ax = axes[0]
    cats = ['Total', 'Type 1', 'Type 2']
    v1 = [s1_summary['total_vehicles'], s1_summary['vtype_counts'].get(1,0), s1_summary['vtype_counts'].get(2,0)]
    v2 = [s2_summary['total_vehicles'], s2_summary['vtype_counts'].get(1,0), s2_summary['vtype_counts'].get(2,0)]
    x = np.arange(3); w = 0.35
    ax.bar(x-w/2, v1, w, label='Min Vehicles', color='#4CAF50')
    ax.bar(x+w/2, v2, w, label='Min Cost', color='#2196F3')
    ax.set_xticks(x); ax.set_xticklabels(cats)
    ax.set_ylabel('Count'); ax.set_title('Vehicle Comparison'); ax.legend()
    for xi, vi in zip(x, v1): ax.text(xi-w/2, vi+0.3, str(vi), ha='center', fontsize=9)
    for xi, vi in zip(x, v2): ax.text(xi+w/2, vi+0.3, str(vi), ha='center', fontsize=9)
    ax = axes[1]
    costs = [s1_summary['total_cost'], s2_summary['total_cost']]
    bars = ax.bar(['Min Vehicles', 'Min Cost'], costs, color=['#FF9800', '#9C27B0'])
    ax.set_ylabel('Yuan'); ax.set_title('Total Cost')
    for b, v in zip(bars, costs):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+100, f'{v} Yuan', ha='center', va='bottom', fontweight='bold')
    ax = axes[2]
    cids = ['G1', 'G2', 'G3', 'G4', 'G5']
    r1 = [s1_summary['cargo_counts'][c] for c in cids]
    r2 = [s2_summary['cargo_counts'][c] for c in cids]
    x = np.arange(5); w = 0.35
    ax.bar(x-w/2, r1, w, label='Min Vehicles', color='#4CAF50')
    ax.bar(x+w/2, r2, w, label='Min Cost', color='#2196F3')
    ax.set_xticks(x); ax.set_xticklabels(cids)
    ax.set_ylabel('Loaded Count'); ax.set_title('Cargo by Type'); ax.legend()
    plt.tight_layout()
    if save: plt.savefig(save, dpi=150, bbox_inches='tight')
    plt.close()


def export_plan(packers, vtypes, filename='subproblem2_plan.txt'):
    with open(filename, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("Subproblem 2: Minimize Total Cost - Packing Plan\n")
        f.write("=" * 70 + "\n\n")
        for i, (pk, vt) in enumerate(zip(packers, vtypes)):
            v = pk.v
            f.write(f"--- Vehicle {i+1} (Type {vt}: {v.length}*{v.width}*{v.height}cm, MaxLoad={v.max_weight}kg, Cost={v.cost}Yuan) ---\n")
            f.write(f"  Items: {len(pk.items)}, Weight: {pk.total_weight}/{v.max_weight}kg ({pk.weight_util():.1f}%), Space: {pk.space_util():.1f}%\n")
            f.write(f"  {'No.':<6}{'Cargo':<8}{'Type':<14}{'x':<10}{'y':<10}{'z':<10}{'L':<8}{'W':<8}{'H':<8}{'Weight':<8}\n")
            for j, (x,y,z,l,w,h,cid,ctype,wt) in enumerate(pk.items):
                f.write(f"  {j+1:<6}{cid:<8}{ctype:<14}{x:<10}{y:<10}{z:<10}{l:<8}{w:<8}{h:<8}{wt:<8}\n")
            f.write("\n")
    print(f"  Plan exported: {filename}")


# ==================== 主程序 ====================

def main():
    print("\nBasic Data:")
    for v in VEHICLES_PROBLEM:
        vpc = v.volume / v.cost
        print(f"  {v.name}: {v.length}*{v.width}*{v.height}cm, {v.max_weight}kg, {v.cost} Yuan/trip, Vol/Cost={vpc:.0f} cm^3/Yuan")
    for c in CARGOS:
        print(f"  {c.cargo_id} ({c.cargo_type}): {c.length}*{c.width}*{c.height}cm, {c.weight}kg, qty={c.quantity}")
    total_items = sum(c.quantity for c in CARGOS)
    total_weight = sum(c.quantity*c.weight for c in CARGOS)
    total_volume = sum(c.quantity*c.volume for c in CARGOS)
    print(f"\nTotal: {total_items} items, {total_weight} kg, {total_volume} cm^3")
    print(f"\nCost Analysis:")
    print(f"  Vehicle 1 Vol/Cost: {VEHICLES_PROBLEM[0].volume/VEHICLES_PROBLEM[0].cost:.0f} cm^3/Yuan (cheaper per trip: 450)")
    print(f"  Vehicle 2 Vol/Cost: {VEHICLES_PROBLEM[1].volume/VEHICLES_PROBLEM[1].cost:.0f} cm^3/Yuan (better efficiency)")
    print(f"  Strategy: Try multiple vehicle-order strategies, pick the lowest total cost")

    # 加载验证数据集(货物尺寸)
    print("\nLoading validation cargo data from attachment 2...")
    val_cargos = load_validation_data()
    if val_cargos:
        print(f"  Loaded {len(val_cargos)} cargo types from validation data")
        for vc in val_cargos:
            print(f"    {vc['name']}: {vc['length']}x{vc['width']}x{vc['height']} mm")
    else:
        print("  Using problem-defined cargo only")

    packers, vtypes = solve()
    summary = print_results(packers, vtypes)

    print("\nGenerating visualizations...")
    draw_summary(summary, save='subproblem2_summary.png')
    print("  Summary saved: subproblem2_summary.png")

    n_show = min(5, len(packers))
    for i in range(n_show):
        path = f'sub2_v{i+1}_type{vtypes[i]}.png'
        draw_vehicle(packers[i], vtypes[i], i, save=path)
        print(f"  Vehicle {i+1} saved: {path}")

    # Comparison with subproblem1
    try:
        import subprocess, re
        result = subprocess.run([sys.executable, 'subproblem1.py'], capture_output=True, text=True, timeout=600)
        output = result.stdout
        s1_v = int(re.search(r'Total vehicles: (\d+)', output).group(1))
        s1_cost = int(re.search(r'Total cost: (\d+)', output).group(1))
        s1_v1 = int(re.search(r'Type 1: (\d+)', output).group(1))
        s1_v2 = int(re.search(r'Type 2: (\d+)', output).group(1))
        s1_items = int(re.search(r'Total items loaded: (\d+)', output).group(1))
        cargo_re = re.findall(r'(\w+): (\d+)/\d+', output)
        s1_cargo = {cid: int(cnt) for cid, cnt in cargo_re}
        s1_summary = {'total_vehicles': s1_v, 'vtype_counts': {1: s1_v1, 2: s1_v2},
                      'total_cost': s1_cost, 'total_items': s1_items, 'cargo_counts': s1_cargo}
        draw_comparison_with_sub1(s1_summary, summary, save='problem2_sub1_vs_sub2.png')
        print("  Comparison saved: problem2_sub1_vs_sub2.png")
    except Exception as e:
        print(f"  Comparison skipped: {e}")

    export_plan(packers, vtypes)

    # 验证数据集车型泛化性测试
    val_results = test_with_validation_vehicles()

    print("\nDONE!")


if __name__ == '__main__':
    main()
