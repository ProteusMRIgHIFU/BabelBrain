SCRIPT_DIR=$( cd -- "$( dirname -- "$0" )" &> /dev/null && pwd )
target="/mac_arm64/lib/"
echo ${SCRIPT_DIR}
OLD_DYLD=$DYLD_LIBRARY_PATH
export DYLD_LIBRARY_PATH="${SCRIPT_DIR}${target}":$DYLD_LIBRARY_PATH
"$SCRIPT_DIR/mac_arm64/bin/elastix" -loglevel off -f "$1" -m "$2" -out "$3"  -p "$4"  > /dev/null
output=$?
export DYLD_LIBRARY_PATH=$OLD_DYLD
echo "elastix ended with code " $output
if [ $output -eq 0 ]; then
    true
else
    false
fi