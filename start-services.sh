#!/bin/bash
#
# start-services.sh — 批量 / 单独启动 Spring Boot 服务
#
# 用法:
#   ./start-services.sh             启动全部 5 个（跳过已运行的）
#   ./start-services.sh all         同上
#   ./start-services.sh llm         只启动 llm-service
#   ./start-services.sh user        只启动 user-service
#   ./start-services.sh notify      只启动 notification-service
#   ./start-services.sh rule        只启动 rule-service
#   ./start-services.sh gateway     只启动 service-gateway
#   ./start-services.sh status      查看所有服务状态
#   ./start-services.sh stop        停止全部
#   ./start-services.sh stop llm    停止某一个
#

set -euo pipefail

LOG_DIR="logs"
mkdir -p "$LOG_DIR"

# ── 服务定义 ──────────────────────────────────────────────
# 格式: "screen名|显示名|jar文件|Xms|Xmx"
declare -A SERVICE_JAR SERVICE_XMS SERVICE_XMX

SERVICE_JAR[llm]="llm-service.jar"
SERVICE_XMS[llm]="512m"
SERVICE_XMX[llm]="1024m"

SERVICE_JAR[user]="user-service.jar"
SERVICE_XMS[user]="256m"
SERVICE_XMX[user]="512m"

SERVICE_JAR[notify]="notification-service.jar"
SERVICE_XMS[notify]="256m"
SERVICE_XMX[notify]="512m"

SERVICE_JAR[rule]="rule-service.jar"
SERVICE_XMS[rule]="256m"
SERVICE_XMX[rule]="512m"

SERVICE_JAR[gateway]="service-gateway.jar"
SERVICE_XMS[gateway]="256m"
SERVICE_XMX[gateway]="512m"

# 显示名（用于日志输出）
declare -A DISPLAY_NAME
DISPLAY_NAME[llm]="llm-service"
DISPLAY_NAME[user]="user-service"
DISPLAY_NAME[notify]="notification-service"
DISPLAY_NAME[rule]="rule-service"
DISPLAY_NAME[gateway]="service-gateway"

ALL_KEYS=(llm user notify rule gateway)


# ── 工具函数 ──────────────────────────────────────────────

is_running() {
    local key="$1"
    screen -ls 2>/dev/null | grep -q "\.${key}\s"
}

start_one() {
    local key="$1"

    if is_running "$key"; then
        echo "[skip] ${DISPLAY_NAME[$key]} 已经在运行"
        return 0
    fi

    local jar="${SERVICE_JAR[$key]}"
    local xms="${SERVICE_XMS[$key]}"
    local xmx="${SERVICE_XMX[$key]}"
    local log="$LOG_DIR/${DISPLAY_NAME[$key]}.log"

    echo "[start] ${DISPLAY_NAME[$key]} (${xms}/${xmx}) ..."

    screen -dmS "$key" bash -c \
        "java -Xms${xms} -Xmx${xmx} -jar ${jar} > ${log} 2>&1"

    # 给 JVM 一点时间启动，做个快速存活检查
    sleep 1
    if is_running "$key"; then
        echo "  -> 已启动 (screen: ${key}, log: ${log})"
    else
        echo "  -> 警告: screen 会话创建了但可能立即退出了，查看日志: ${log}"
    fi
}

stop_one() {
    local key="$1"

    if ! is_running "$key"; then
        echo "[skip] ${DISPLAY_NAME[$key]} 未在运行"
        return 0
    fi

    echo "[stop] ${DISPLAY_NAME[$key]} ..."
    screen -S "$key" -X quit 2>/dev/null || true
    sleep 0.5

    if is_running "$key"; then
        echo "  -> 还在运行，强制 kill ..."
        screen -S "$key" -X quit 2>/dev/null || true
    else
        echo "  -> 已停止"
    fi
}

show_status() {
    echo "=============================="
    printf "%-28s %s\n" "服务" "状态"
    echo "------------------------------"
    local running=0 total=0
    for key in "${ALL_KEYS[@]}"; do
        total=$((total + 1))
        if is_running "$key"; then
            printf "%-28s %s\n" "${DISPLAY_NAME[$key]}" "● 运行中"
            running=$((running + 1))
        else
            printf "%-28s %s\n" "${DISPLAY_NAME[$key]}" "○ 未启动"
        fi
    done
    echo "------------------------------"
    echo "共 ${running}/${total} 个在运行"
    echo "=============================="
}

stop_all() {
    for key in "${ALL_KEYS[@]}"; do
        stop_one "$key"
    done
}

start_all() {
    for key in "${ALL_KEYS[@]}"; do
        start_one "$key"
    done
}


# ── 入口 ──────────────────────────────────────────────────

NAME_TO_KEY() {
    case "${1:-}" in
        llm|llm-service)       echo llm ;;
        user|user-service)     echo user ;;
        notify|notification*)  echo notify ;;
        rule|rule-service)     echo rule ;;
        gateway|service-gateway) echo gateway ;;
        *)                     echo "" ;;
    esac
}

print_usage() {
    echo "用法: $0 [all|status|stop|llm|user|notify|rule|gateway]"
    echo ""
    echo "  all      启动全部（默认）"
    echo "  status   查看状态"
    echo "  stop     停止全部"
    echo "  stop <服务名>  停止指定服务"
    echo "  <服务名> 单独启动指定服务（跳过已运行的）"
}

main() {
    local cmd="${1:-all}"

    case "$cmd" in
        all)
            start_all
            ;;
        status)
            show_status
            ;;
        stop)
            if [[ -n "${2:-}" ]]; then
                local key
                key=$(NAME_TO_KEY "$2")
                if [[ -z "$key" ]]; then
                    echo "未知服务: $2"
                    echo "可选: llm | user | notify | rule | gateway"
                    exit 1
                fi
                stop_one "$key"
            else
                stop_all
            fi
            ;;
        llm|user|notify|rule|gateway)
            start_one "$cmd"
            ;;
        llm-service)       start_one llm ;;
        user-service)      start_one user ;;
        notification-service|notification) start_one notify ;;
        rule-service)      start_one rule ;;
        service-gateway)   start_one gateway ;;
        -h|--help|help)
            print_usage
            ;;
        *)
            # 尝试从别名映射
            local key
            key=$(NAME_TO_KEY "$cmd")
            if [[ -n "$key" ]]; then
                start_one "$key"
            else
                echo "未知参数: $cmd"
                print_usage
                exit 1
            fi
            ;;
    esac

    # 简略状态（除非本身就是 status 命令）
    if [[ "$cmd" != "status" ]]; then
        echo ""
        show_status
    fi
}

main "${@}"
