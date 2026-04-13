#!/bin/bash
# BiasAudit-Bench 
# 

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_NAME="BiasAudit-Bench"
VENV_DIR=".venv_test"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="deployment_test_${TIMESTAMP}.log"

# 
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 
log() {
    echo -e "${BLUE}[$(date +'%Y-%m-%d %H:%M:%S')]${NC} $1" | tee -a "$LOG_FILE"
}

success() {
    echo -e "${GREEN} $1${NC}" | tee -a "$LOG_FILE"
}

error() {
    echo -e "${RED} $1${NC}" | tee -a "$LOG_FILE"
}

warning() {
    echo -e "${YELLOW}! $1${NC}" | tee -a "$LOG_FILE"
}

# 
print_banner() {
    cat << "EOF"

                                                                
   BiasAudit-Bench                             
                                                                
                                              
   1.                                              
   2.                                              
   3.                                              
   4.                                              
   5.                                            
   6.                                              
                                                                

EOF
}

# 
check_environment() {
    log "================================================"
    log "Step 1: "
    log "================================================"
    
    # Python
    if command -v python3 &> /dev/null; then
        PYTHON_VERSION=$(python3 --version)
        success "Python: $PYTHON_VERSION"
    else
        error "Python 3 "
        exit 1
    fi
    
    # Git
    if command -v git &> /dev/null; then
        success "Git: $(git --version)"
    else
        warning "Git  ()"
    fi
    
    # pip
    if command -v pip3 &> /dev/null; then
        success "pip: $(pip3 --version)"
    else
        error "pip3 "
        exit 1
    fi
    
    # GPU ()
    if command -v nvidia-smi &> /dev/null; then
        GPU_COUNT=$(nvidia-smi --list-gpus | wc -l)
        success "NVIDIA GPU detected: $GPU_COUNT GPU(s)"
        nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a "$LOG_FILE"
    else
        warning "NVIDIA GPU (CPU)"
    fi
    
    # 
    DISK_AVAILABLE=$(df -h "$SCRIPT_DIR" | awk 'NR==2 {print $4}')
    log ": $DISK_AVAILABLE"
    
    echo ""
}

# 
setup_venv() {
    log "================================================"
    log "Step 2: "
    log "================================================"
    
    if [ -d "$VENV_DIR" ]; then
        warning ""
    else
        log ": $VENV_DIR"
        python3 -m venv "$VENV_DIR"
        success ""
    fi
    
    # 
    source "$VENV_DIR/bin/activate"
    log ""
    
    # 
    PYTHON_IN_VENV=$(which python)
    log "Python: $PYTHON_IN_VENV"
    
    # 
    log " pip, setuptools  wheel..."
    pip install -U pip setuptools wheel --quiet
    success ""
    
    echo ""
}

# 
install_dependencies() {
    log "================================================"
    log "Step 3: "
    log "================================================"
    
    log " BiasAudit-Bench..."
    pip install -e . --quiet 2>&1 | tee -a "$LOG_FILE"
    success ""
    
    # 
    log "..."
    if python -c "import biasaudit_bench" 2>/dev/null; then
        success "biasaudit_bench "
    else
        error "biasaudit_bench "
        exit 1
    fi
    
    # 
    log "..."
    for package in torch transformers numpy pandas pillow scipy seaborn matplotlib; do
        if python -c "import $package" 2>/dev/null; then
            VERSION=$(python -c "import $package; print($package.__version__)" 2>/dev/null || echo "unknown")
            success "$package: $VERSION"
        else
            error "$package "
        fi
    done
    
    echo ""
}

# 
verify_cli() {
    log "================================================"
    log "Step 4: CLI"
    log "================================================"
    
    # CLI
    if biasaudit-bench --help &>/dev/null; then
        success "biasaudit-bench CLI "
    else
        error "biasaudit-bench CLI "
        exit 1
    fi
    
    # 
    log ":"
    biasaudit-bench --help 2>&1 | grep -E "^\s+{" -A 20 | head -25 | tee -a "$LOG_FILE"
    
    echo ""
}

# 
validate_project() {
    log "================================================"
    log "Step 5: "
    log "================================================"
    
    log "..."
    if biasaudit-bench validate --root . 2>&1 | tee -a "$LOG_FILE"; then
        success ""
    else
        warning ""
    fi
    
    # 
    log "..."
    KEY_FILES=(
        "pyproject.toml"
        "README.md"
        "biasaudit_bench/__init__.py"
        "biasaudit_bench/cli.py"
        "step14_balanced_k_results.csv"
        "step15_significance_table.csv"
    )
    
    for file in "${KEY_FILES[@]}"; do
        if [ -f "$file" ] || [ -d "$file" ]; then
            success " $file"
        else
            warning " $file ()"
        fi
    done
    
    echo ""
}

# 
test_report_generation() {
    log "================================================"
    log "Step 6: "
    log "================================================"
    
    OUTPUT_DIR="benchmark_dist_test_${TIMESTAMP}"
    log ": $OUTPUT_DIR"
    
    if biasaudit-bench report --root . --out-dir "$OUTPUT_DIR" 2>&1 | tee -a "$LOG_FILE"; then
        success ""
        
        # 
        log "..."
        if [ -f "$OUTPUT_DIR/benchmark_manifest.json" ]; then
            success " benchmark_manifest.json "
            log ": $(du -h "$OUTPUT_DIR/benchmark_manifest.json" | awk '{print $1}')"
            log ":"
            head -n 10 "$OUTPUT_DIR/benchmark_manifest.json" | tee -a "$LOG_FILE"
        else
            error "benchmark_manifest.json "
        fi
        
        if [ -f "$OUTPUT_DIR/benchmark_summary.md" ]; then
            success " benchmark_summary.md "
            log ": $(du -h "$OUTPUT_DIR/benchmark_summary.md" | awk '{print $1}')"
            log ": $(wc -l < "$OUTPUT_DIR/benchmark_summary.md")"
        else
            error "benchmark_summary.md "
        fi
    else
        error ""
        exit 1
    fi
    
    echo ""
}

# GPU ()
test_gpu_support() {
    log "================================================"
    log "Step 7: GPU"
    log "================================================"
    
    if ! command -v nvidia-smi &> /dev/null; then
        warning "NVIDIA GPUGPU"
        echo ""
        return
    fi
    
    log "PyTorch GPU..."
    python << 'PYTHON_END'
import torch
import sys

print(f"CUDA Available: {torch.cuda.is_available()}")
print(f"CUDA Version: {torch.version.cuda}")
print(f"cuDNN Version: {torch.backends.cudnn.version()}")
print(f"GPU Count: {torch.cuda.device_count()}")

if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"  Memory: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.2f} GB")
else:
    print("CUDA ", file=sys.stderr)
PYTHON_END
    
    # Transformers GPU
    log "Transformers GPU..."
    python << 'PYTHON_END'
from transformers import pipeline
import torch

print(f"Default device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

# pipelineGPU
try:
    pipe = pipeline("text-classification", model="distilbert-base-uncased-finetuned-sst-2-english")
    result = pipe("This movie is great!")
    print(f"Pipeline test passed: {result}")
except Exception as e:
    print(f"Pipeline test warning: {e}")
PYTHON_END
    
    success "GPU"
    
    echo ""
}

# 
run_performance_test() {
    log "================================================"
    log "Step 8: "
    log "================================================"
    
    log "..."
    
    python << 'PYTHON_END'
import time
import numpy as np
import pandas as pd
from pathlib import Path

print("")
print("=" * 50)

# 1: 
print("\n1. CSV...")
start = time.time()
df = pd.read_csv("step14_balanced_k_results.csv")
elapsed = time.time() - start
print(f"    {len(df)} : {elapsed:.3f}")
print(f"   : {df.shape}")

# 2: 
print("\n2. ...")
start = time.time()
means = df.groupby('k_value').mean(numeric_only=True)
elapsed = time.time() - start
print(f"   : {elapsed:.3f}")

# 3: 
print("\n3. ...")
memory_df = df.memory_usage(deep=True).sum() / 1024**2
print(f"   DataFrame: {memory_df:.2f} MB")

print("\n" + "=" * 50)
print("")
PYTHON_END
    
    success ""
    
    echo ""
}

# 
generate_final_report() {
    log "================================================"
    log "Step 9: "
    log "================================================"
    
    REPORT_FILE="deployment_report_${TIMESTAMP}.md"
    
    cat > "$REPORT_FILE" << EOF
# BiasAudit-Bench 

****: $(date '+%Y-%m-%d %H:%M:%S')
****: $PROJECT_NAME
****: $LOG_FILE

## 

\`\`\`
Python: $(python3 --version)
pip: $(pip3 --version)
: $(uname -s)
: $(hostname)
\`\`\`

## 

- ****: $VENV_DIR
- ****: $SCRIPT_DIR
- ****: $TIMESTAMP

## 

|  |  |  |
|-----|-----|------|
| 1 |  |   |
| 2 |  |   |
| 3 |  |   |
| 4 | CLI |   |
| 5 |  |   |
| 6 |  |   |
| 7 | GPU |   |
| 8 |  |   |

## 

\`\`\`
$(pip list)
\`\`\`

## 

: $LOG_FILE

## 

1. ****:
   \`\`\`bash
   source $VENV_DIR/bin/activate
   biasaudit-bench --help
   \`\`\`

2. **GPU**:  DEPLOYMENT_GUIDE.md GPU

3. ****: 
   \`\`\`bash
   biasaudit-bench pipeline --config pipeline_config.example.yaml
   \`\`\`

## 

- ****: techteam@cse.cuhk.edu.hk
- **SLURM**: https://i.cse.cuhk.edu.hk/slurm-step-by-step-example/
- ****: [Issue]

---

EOF
    
    success ": $REPORT_FILE"
    log ":"
    head -30 "$REPORT_FILE" | tee -a "$LOG_FILE"
    
    echo ""
}

# 
cleanup_and_summary() {
    log "================================================"
    log ""
    log "================================================"
    
    cat << EOF


                                                               
           BiasAudit-Bench                       
                                                               
  :                                                    
  - : $LOG_FILE                         
  - : $REPORT_FILE                    
                                                               
  :                                            
  \$ source $VENV_DIR/bin/activate                            
                                                               
  :                                                     
  1.  DEPLOYMENT_GUIDE.md                  
  2.  pipeline_config.example.yaml                 
  3. GPU SLURM                     
                                                               


EOF
    
    log ": $LOG_FILE"
    log "GPU: DEPLOYMENT_GUIDE.md"
}

# 
main() {
    print_banner
    
    cd "$SCRIPT_DIR"
    
    # 
    check_environment
    setup_venv
    install_dependencies
    verify_cli
    validate_project
    test_report_generation
    test_gpu_support
    run_performance_test
    generate_final_report
    cleanup_and_summary
    
    log ""
}

# 
trap 'error ""; exit 1' INT TERM

# 
main "$@"
