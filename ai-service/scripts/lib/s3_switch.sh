# The switch for everything that uses Amazon S3, as in app/config/s3_switch.py. For scripts to source.

s3_enabled() {
    case "$(printf '%s' "${RINGRIFT_S3_ENABLED:-}" | tr -d '[:space:]' | tr '[:upper:]' '[:lower:]')" in
        1 | true | yes | on) return 0 ;;
        *) return 1 ;;
    esac
}
