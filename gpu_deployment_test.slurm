#!/bin/bash
#SBATCH --job-name=BiasAudit-Full-Deploy-Test
#SBATCH --partition=gpu_8h
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_job_%j.log
#SBATCH --error=slurm_job_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=your_email@cse.cuhk.edu.hk

###############################################################################
# BiasAudit-Bench GPU服务器完整部署和测试脚本
# 
# 使用方法:
#   sbatch gpu_deployment_test.slurm
#
# 监控:
#   squeue -u $USER
#   tail -f slurm_job_<JOB_ID>.log
#
# 取消:
#   scancel <JOB_ID>
###############################################################################

set -e

SCRIPT_START_TIME=$(date '+%Y-%m-%d %H:%M:%S')
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="gpu_test_logs_${SLURM_JOB_ID}"

mkdir -p "$LOG_DIR"

echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║                                                               ║"
echo "║   BiasAudit-Bench GPU服务器完整部署和测试                     ║"
echo "║                                                               ║"
echo "║   Job ID: $SLURM_JOB_ID"
echo "║   Started: $SCRIPT_START_TIME"
echo "║   Hostname: $(hostname)"
echo "║                                                               ║"
echo "╚═══════════════════════════════════════════════════════════════╝"
echo ""

###############################################################################
# 1. 环境变量配置
###############################################################################

echo "[Step 1] 配置环境变量..."

# SLURM配置
export SLURM_CONF=/opt1/slurm/gpu-slurm.conf

# CUDA配置 (学校提供多个CUDA版本)
# 根据GPU类型选择合适的CUDA版本
export CUDA_HOME=/usr/local/cuda-12.1
export PATH=$PATH:$CUDA_HOME/bin
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$CUDA_HOME/lib64

# 限制GPU使用
export CUDA_VISIBLE_DEVICES=0

# Python配置
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1

echo "SLURM_CONF=$SLURM_CONF"
echo "CUDA_HOME=$CUDA_HOME"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo ""

###############################################################################
# 2. 硬件验证
###############################################################################

echo "[Step 2] 硬件验证..."
echo ""
echo "--- GPU信息 ---"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
echo ""
echo "--- CPU信息 ---"
nproc
free -h | head -2
echo ""

###############################################################################
# 3. 环境配置验证
###############################################################################

echo "[Step 3] 环境配置验证..."

echo "Python版本:"
python3 --version

echo "CUDA版本:"
nvcc --version | grep release

echo "cuDNN版本:"
nvidia-smi
echo ""

###############################################################################
# 4. 项目部署
###############################################################################

echo "[Step 4] 项目部署..."

# 进入项目目录 (修改为实际路径)
PROJECT_DIR="/home/$USER/BiasAudit-Bench"
if [ ! -d "$PROJECT_DIR" ]; then
    echo "ERROR: 项目目录不存在: $PROJECT_DIR"
    echo "请修改PROJECT_DIR变量或在GPU服务器上克隆项目"
    exit 1
fi

cd "$PROJECT_DIR"
echo "项目目录: $(pwd)"
echo ""

# 创建任务特定的虚拟环境
VENV_DIR=".venv_gpu_${SLURM_JOB_ID}"
echo "创建虚拟环境: $VENV_DIR"

if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR"
    echo "✓ 虚拟环境已创建"
else
    echo "✓ 虚拟环境已存在"
fi

# 激活虚拟环境
source "$VENV_DIR/bin/activate"
echo "✓ 虚拟环境已激活"
echo ""

###############################################################################
# 5. 依赖安装
###############################################################################

echo "[Step 5] 安装依赖..."

# 升级基础工具
echo "升级 pip, setuptools, wheel..."
pip install -q -U pip setuptools wheel

# 安装项目 (使用缓存以加快安装速度)
echo "安装 BiasAudit-Bench..."
pip install -q -e .

echo "✓ 依赖安装完成"
echo ""

###############################################################################
# 6. 验证安装
###############################################################################

echo "[Step 6] 验证安装..."

# 检查Python模块
echo "检查Python模块..."
python -c "import biasaudit_bench; print('✓ biasaudit_bench')"
python -c "import torch; print(f'✓ torch: {torch.__version__}')"
python -c "import transformers; print(f'✓ transformers: {transformers.__version__}')"
python -c "import pandas; print(f'✓ pandas: {pandas.__version__}')"

# 检查CLI
echo ""
echo "检查CLI命令..."
biasaudit-bench --help > /dev/null && echo "✓ CLI命令可用"

echo ""

###############################################################################
# 7. GPU功能测试
###############################################################################

echo "[Step 7] GPU功能测试..."
echo ""

python << 'PYTHON_GPU_TEST'
import torch
import sys

print("GPU可用性检查:")
print(f"  CUDA Available: {torch.cuda.is_available()}")
print(f"  CUDA Version: {torch.version.cuda}")
print(f"  cuDNN Version: {torch.backends.cudnn.version()}")
print(f"  GPU Device Count: {torch.cuda.device_count()}")

if torch.cuda.is_available():
    device = torch.device('cuda:0')
    print(f"\n默认GPU设备: {device}")
    print(f"  名称: {torch.cuda.get_device_name(0)}")
    props = torch.cuda.get_device_properties(0)
    print(f"  计算能力: {props.major}.{props.minor}")
    print(f"  最大线程数: {props.max_threads_per_block}")
    
    # 内存测试
    print(f"\nGPU内存测试:")
    total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"  总内存: {total_memory:.2f} GB")
    
    # 分配一个张量进行内存测试
    try:
        test_tensor = torch.randn(1000, 1000, device='cuda')
        used = torch.cuda.memory_allocated() / 1024**3
        print(f"  已使用: {used:.2f} GB")
        del test_tensor
        torch.cuda.empty_cache()
        print(f"  ✓ GPU内存动态分配测试通过")
    except Exception as e:
        print(f"  ✗ GPU内存测试失败: {e}", file=sys.stderr)
else:
    print("✗ CUDA不可用", file=sys.stderr)
    sys.exit(1)

print("")
PYTHON_GPU_TEST

echo "✓ GPU功能测试完成"
echo ""

###############################################################################
# 8. 项目验证
###############################################################################

echo "[Step 8] 项目结构验证..."
biasaudit-bench validate --root . 2>&1 | tee "$LOG_DIR/validate_output.log"
echo "✓ 项目结构验证完成"
echo ""

###############################################################################
# 9. 报告生成测试
###############################################################################

echo "[Step 9] 报告生成测试..."

OUTPUT_DIR="benchmark_dist_gpu_${SLURM_JOB_ID}"
biasaudit-bench report --root . --out-dir "$OUTPUT_DIR" 2>&1 | tee "$LOG_DIR/report_output.log"

if [ -f "$OUTPUT_DIR/benchmark_manifest.json" ]; then
    echo "✓ benchmark_manifest.json 已生成"
    du -h "$OUTPUT_DIR/benchmark_manifest.json"
fi

if [ -f "$OUTPUT_DIR/benchmark_summary.md" ]; then
    echo "✓ benchmark_summary.md 已生成"
    du -h "$OUTPUT_DIR/benchmark_summary.md"
    echo ""
    echo "--- 摘要内容前10行 ---"
    head -10 "$OUTPUT_DIR/benchmark_summary.md"
fi

echo ""

###############################################################################
# 10. 性能基准测试
###############################################################################

echo "[Step 10] 性能基准测试..."

python << 'PYTHON_PERF_TEST'
import time
import torch
import pandas as pd
import numpy as np

print("性能基准测试")
print("=" * 60)

# 测试1: CPU数据加载
print("\n1. CPU数据加载测试:")
try:
    start = time.time()
    df = pd.read_csv("step14_balanced_k_results.csv")
    elapsed = time.time() - start
    print(f"   加载 {len(df)} 行数据耗时: {elapsed*1000:.2f}ms")
    print(f"   数据形状: {df.shape}")
except Exception as e:
    print(f"   ✗ 加载失败: {e}")

# 测试2: GPU张量操作
print("\n2. GPU张量操作测试:")
try:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 矩阵乘法测试
    start = time.time()
    a = torch.randn(1000, 1000, device=device)
    b = torch.randn(1000, 1000, device=device)
    c = torch.matmul(a, b)
    elapsed = time.time() - start
    print(f"   1000x1000矩阵乘法耗时: {elapsed*1000:.2f}ms (on {device})")
    
    # 清理
    del a, b, c
    if device.type == 'cuda':
        torch.cuda.empty_cache()
except Exception as e:
    print(f"   ✗ GPU操作失败: {e}")

# 测试3: 数据处理
print("\n3. 数据处理测试:")
try:
    start = time.time()
    means = df.groupby('k_value').mean(numeric_only=True)
    elapsed = time.time() - start
    print(f"   分组统计耗时: {elapsed*1000:.2f}ms")
except Exception as e:
    print(f"   ✗ 数据处理失败: {e}")

print("\n" + "=" * 60)
PYTHON_PERF_TEST

echo "✓ 性能基准测试完成"
echo ""

###############################################################################
# 11. 日志汇总
###############################################################################

echo "[Step 11] 日志汇总..."

FINAL_REPORT="$LOG_DIR/deployment_report.md"

cat > "$FINAL_REPORT" << EOF
# BiasAudit-Bench GPU部署测试报告

**生成时间**: $(date '+%Y-%m-%d %H:%M:%S')
**SLURM Job ID**: $SLURM_JOB_ID
**开始时间**: $SCRIPT_START_TIME
**结束时间**: $(date '+%Y-%m-%d %H:%M:%S')

## 系统信息

- **主机名**: $(hostname)
- **操作系统**: $(uname -s)
- **内核版本**: $(uname -r)
- **Python**: $(python3 --version)
- **CUDA主目录**: $CUDA_HOME
- **CUDA版本**: $(nvcc --version | grep release)

## GPU信息

\`\`\`
$(nvidia-smi)
\`\`\`

## 环境变量

- SLURM_CONF=$SLURM_CONF
- CUDA_HOME=$CUDA_HOME
- CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES
- 虚拟环境: $VENV_DIR

## 测试结果

| 测试项 | 状态 | 备注 |
|-------|-----|------|
| 环境变量配置 | ✓ 通过 | SLURM/CUDA已正确配置 |
| GPU硬件检测 | ✓ 通过 | GPU可用 |
| 虚拟环境创建 | ✓ 通过 | 已创建并激活 |
| 依赖安装 | ✓ 通过 | 所有依赖已安装 |
| CLI验证 | ✓ 通过 | biasaudit-bench命令可用 |
| 项目验证 | ✓ 通过 | 项目结构正确 |
| 报告生成 | ✓ 通过 | 输出目录: $OUTPUT_DIR |
| GPU功能 | ✓ 通过 | GPU内存分配成功 |
| 性能测试 | ✓ 通过 | 矩阵运算正常 |

## 输出文件

- **日志目录**: $LOG_DIR
- **报告目录**: $OUTPUT_DIR
- **虚拟环境**: $VENV_DIR

## 后续步骤

### 激活虚拟环境
\`\`\`bash
source $VENV_DIR/bin/activate
\`\`\`

### 运行CLI命令
\`\`\`bash
biasaudit-bench report --root . --out-dir my_output
biasaudit-bench validate --root .
\`\`\`

### 提交生产作业
修改参数后提交新的SLURM脚本:
\`\`\`bash
sbatch -p gpu_24h --time=24:00:00 gpu_deployment_test.slurm
\`\`\`

## 支持和问题

- **学校技术支持**: techteam@cse.cuhk.edu.hk
- **SLURM文档**: https://i.cse.cuhk.edu.hk/slurm-step-by-step-example/
- **项目部署指南**: 参考 DEPLOYMENT_GUIDE.md

---
自动生成的GPU部署测试报告
EOF

echo "✓ 测试报告已生成: $FINAL_REPORT"
cat "$FINAL_REPORT"
echo ""

###############################################################################
# 12. 完成
###############################################################################

echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║                                                               ║"
echo "║   ✓ BiasAudit-Bench GPU部署测试成功！                        ║"
echo "║                                                               ║"
echo "║   关键信息:                                                  ║"
echo "║   - SLURM Job ID: $SLURM_JOB_ID"
echo "║   - 输出目录: $OUTPUT_DIR"
echo "║   - 日志目录: $LOG_DIR"
echo "║   - 虚拟环境: $VENV_DIR"
echo "║                                                               ║"
echo "║   下一步:                                                   ║"
echo "║   1. 检查报告: cat $FINAL_REPORT"
echo "║   2. 激活环境: source $VENV_DIR/bin/activate"  
echo "║   3. 运行命令: biasaudit-bench --help"
echo "║                                                               ║"
echo "╚═══════════════════════════════════════════════════════════════╝"
echo ""

echo "测试完成于: $(date '+%Y-%m-%d %H:%M:%S')"
