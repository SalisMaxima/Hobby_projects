#!/bin/bash

# Linux Mint Maintenance and Cleanup Script
# Discovers cleanup opportunities and performs maintenance tasks

# Don't use set -e - we want the script to continue even if some commands fail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print section headers
print_header() {
    echo -e "\n${BLUE}═══════════════════════════════════════════════════════════${NC}"
    echo -e "${BLUE}  $1${NC}"
    echo -e "${BLUE}═══════════════════════════════════════════════════════════${NC}\n"
}

# Function to print success messages
print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

# Function to print warnings
print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

# Function to print errors
print_error() {
    echo -e "${RED}✗ $1${NC}"
}

# Function to get size in human readable format
get_size() {
    du -sh "$1" 2>/dev/null | cut -f1
}

# Check if running with proper permissions
check_permissions() {
    if [ "$EUID" -eq 0 ]; then
        print_warning "Running as root - all cleanup operations will be available"
        IS_ROOT=true
    else
        print_warning "Running as regular user - some operations may require sudo"
        IS_ROOT=false
    fi
}

# Check disk usage
check_disk_usage() {
    print_header "Disk Usage Overview"
    df -h / /home 2>/dev/null | grep -v tmpfs || df -h /

    echo -e "\n${YELLOW}Largest directories in /home/$USER:${NC}"
    du -h --max-depth=1 "$HOME" 2>/dev/null | sort -hr | head -10
}

# Check APT cache
check_apt_cache() {
    print_header "APT Package Cache"

    if [ -d /var/cache/apt/archives ]; then
        cache_size=$(get_size /var/cache/apt/archives)
        cache_count=$(ls /var/cache/apt/archives/*.deb 2>/dev/null | wc -l)

        echo -e "Cache location: /var/cache/apt/archives"
        echo -e "Size: ${YELLOW}$cache_size${NC}"
        echo -e "Package files: $cache_count"

        if [ "$cache_count" -gt 0 ]; then
            echo -e "\n${GREEN}To clean:${NC} sudo apt-get clean"
        fi
    fi
}

# Check for orphaned packages
check_orphaned_packages() {
    print_header "Orphaned Packages"

    if command -v deborphan &> /dev/null; then
        orphans=$(deborphan 2>/dev/null | wc -l)
        if [ "$orphans" -gt 0 ]; then
            echo -e "Found ${YELLOW}$orphans${NC} orphaned packages:"
            deborphan 2>/dev/null | head -20
            [ "$orphans" -gt 20 ] && echo "... and $(($orphans - 20)) more"
            echo -e "\n${GREEN}To remove:${NC} sudo apt-get autoremove"
        else
            print_success "No orphaned packages found"
        fi
    else
        echo -e "Install deborphan for orphaned package detection:"
        echo -e "${GREEN}sudo apt-get install deborphan${NC}"
    fi

    # Check for packages that can be auto-removed
    echo -e "\n${YELLOW}Checking for auto-removable packages...${NC}"
    if apt-get --dry-run autoremove 2>/dev/null | grep -q "0 to remove"; then
        print_success "No auto-removable packages"
    else
        echo -e "Found packages that can be auto-removed"
        echo -e "${GREEN}To clean:${NC} sudo apt-get autoremove"
    fi
}

# Check journal logs
check_journal_logs() {
    print_header "System Journal Logs"

    if command -v journalctl &> /dev/null; then
        journal_size=$(journalctl --disk-usage 2>/dev/null | grep -oE '[0-9]+\.[0-9]+[A-Z]+' | head -1 || echo "unknown")
        echo -e "Journal size: ${YELLOW}$journal_size${NC}"
        echo -e "\n${GREEN}To clean old logs:${NC}"
        echo -e "  sudo journalctl --vacuum-time=7d    # Keep last 7 days"
        echo -e "  sudo journalctl --vacuum-size=100M  # Limit to 100MB"
    fi
}

# Check old log files
check_log_files() {
    print_header "Old Log Files"

    if [ -d /var/log ]; then
        echo -e "Large log files in /var/log:"
        sudo find /var/log -type f -name "*.log" -size +10M -exec ls -lh {} \; 2>/dev/null | awk '{print $9, $5}' | head -10 || echo "None found or permission denied"

        echo -e "\n${YELLOW}Old compressed logs:${NC}"
        old_logs=$(sudo find /var/log -type f \( -name "*.gz" -o -name "*.old" \) 2>/dev/null | wc -l)
        echo -e "Found: $old_logs files"
    fi
}

# Check trash
check_trash() {
    print_header "Trash Bin"

    trash_dir="$HOME/.local/share/Trash"
    if [ -d "$trash_dir" ]; then
        trash_size=$(get_size "$trash_dir")
        trash_count=$(find "$trash_dir/files" -type f 2>/dev/null | wc -l)

        echo -e "Location: $trash_dir"
        echo -e "Size: ${YELLOW}$trash_size${NC}"
        echo -e "Items: $trash_count"

        if [ "$trash_count" -gt 0 ]; then
            echo -e "\n${GREEN}To empty:${NC} rm -rf $trash_dir/files/* $trash_dir/info/*"
        fi
    fi
}

# Check thumbnail cache
check_thumbnails() {
    print_header "Thumbnail Cache"

    thumb_dir="$HOME/.cache/thumbnails"
    if [ -d "$thumb_dir" ]; then
        thumb_size=$(get_size "$thumb_dir")
        thumb_count=$(find "$thumb_dir" -type f 2>/dev/null | wc -l)

        echo -e "Location: $thumb_dir"
        echo -e "Size: ${YELLOW}$thumb_size${NC}"
        echo -e "Files: $thumb_count"

        if [ "$thumb_count" -gt 0 ]; then
            echo -e "\n${GREEN}To clean:${NC} rm -rf $thumb_dir/*"
        fi
    fi
}

# Check browser caches
check_browser_cache() {
    print_header "Browser Caches"

    # Firefox
    firefox_cache="$HOME/.cache/mozilla/firefox"
    if [ -d "$firefox_cache" ]; then
        ff_size=$(get_size "$firefox_cache")
        echo -e "Firefox cache: ${YELLOW}$ff_size${NC}"
    fi

    # Chrome/Chromium
    chrome_cache="$HOME/.cache/google-chrome"
    chromium_cache="$HOME/.cache/chromium"

    if [ -d "$chrome_cache" ]; then
        chrome_size=$(get_size "$chrome_cache")
        echo -e "Chrome cache: ${YELLOW}$chrome_size${NC}"
    fi

    if [ -d "$chromium_cache" ]; then
        chromium_size=$(get_size "$chromium_cache")
        echo -e "Chromium cache: ${YELLOW}$chromium_size${NC}"
    fi

    echo -e "\n${GREEN}Note:${NC} Browser caches are managed by browsers. Clear from browser settings."
}

# Check temporary files
check_temp_files() {
    print_header "Temporary Files"

    # /tmp
    if [ -d /tmp ]; then
        tmp_size=$(get_size /tmp)
        tmp_count=$(find /tmp -type f 2>/dev/null | wc -l)
        echo -e "/tmp size: ${YELLOW}$tmp_size${NC} ($tmp_count files)"
    fi

    # User temp
    if [ -d "$HOME/.cache" ]; then
        cache_size=$(get_size "$HOME/.cache")
        echo -e "User cache (~/.cache): ${YELLOW}$cache_size${NC}"
    fi

    # Find old files in temp
    echo -e "\n${YELLOW}Files in /tmp older than 7 days:${NC}"
    old_tmp=$(sudo find /tmp -type f -mtime +7 2>/dev/null | wc -l)
    echo -e "Count: $old_tmp"
}

# Check for broken symlinks
check_broken_symlinks() {
    print_header "Broken Symbolic Links"

    echo -e "Scanning home directory for broken symlinks..."
    broken_links=$(find "$HOME" -xtype l 2>/dev/null)
    broken_count=$(echo "$broken_links" | grep -c . || echo "0")

    if [ "$broken_count" -gt 0 ]; then
        echo -e "Found ${YELLOW}$broken_count${NC} broken symlinks:"
        echo "$broken_links" | head -20
        [ "$broken_count" -gt 20 ] && echo "... and $(($broken_count - 20)) more"
    else
        print_success "No broken symlinks found in home directory"
    fi
}

# Check for duplicate files (requires fdupes)
check_duplicates() {
    print_header "Duplicate Files"

    if command -v fdupes &> /dev/null; then
        echo -e "Scanning home directory for duplicates (this may take a while)..."
        duplicates=$(fdupes -r "$HOME" 2>/dev/null | grep -v "^$" | wc -l)

        if [ "$duplicates" -gt 0 ]; then
            echo -e "Found potential duplicates. Run manually for details:"
            echo -e "${GREEN}fdupes -r $HOME${NC}"
        else
            print_success "No duplicates found"
        fi
    else
        echo -e "Install fdupes for duplicate file detection:"
        echo -e "${GREEN}sudo apt-get install fdupes${NC}"
    fi
}

# Check system updates
check_updates() {
    print_header "System Updates"

    echo -e "Checking for available updates..."
    sudo apt-get update -qq 2>/dev/null

    upgradable=$(apt list --upgradable 2>/dev/null | grep -c upgradable || echo "0")

    if [ "$upgradable" -gt 1 ]; then
        echo -e "${YELLOW}$((upgradable - 1))${NC} packages can be upgraded"
        echo -e "\n${GREEN}To upgrade:${NC} sudo apt-get upgrade"
        echo -e "${GREEN}To see list:${NC} apt list --upgradable"
    else
        print_success "System is up to date"
    fi
}

# Check old kernels
check_old_kernels() {
    print_header "Old Kernel Images"

    current_kernel=$(uname -r)
    echo -e "Current kernel: ${GREEN}$current_kernel${NC}"

    installed_kernels=$(dpkg -l | grep linux-image | grep -v "$current_kernel" | grep ^ii | wc -l)

    if [ "$installed_kernels" -gt 0 ]; then
        echo -e "\nOld kernel images installed: ${YELLOW}$installed_kernels${NC}"
        dpkg -l | grep linux-image | grep -v "$current_kernel" | grep ^ii | awk '{print $2, $3}'
        echo -e "\n${GREEN}To remove old kernels:${NC} sudo apt-get autoremove --purge"
    else
        print_success "No old kernels to remove"
    fi
}

# Interactive cleanup menu
interactive_cleanup() {
    print_header "Interactive Cleanup"

    echo "Select cleanup operations to perform:"
    echo ""
    echo "1) Clean APT cache (sudo apt-get clean)"
    echo "2) Remove orphaned packages (sudo apt-get autoremove)"
    echo "3) Empty trash bin"
    echo "4) Clear thumbnail cache"
    echo "5) Clean journal logs (keep 7 days)"
    echo "6) Remove old kernels"
    echo "7) ALL OF THE ABOVE"
    echo "0) Exit"
    echo ""
    read -p "Enter choice [0-7]: " choice

    case $choice in
        1)
            echo "Cleaning APT cache..."
            sudo apt-get clean
            print_success "APT cache cleaned"
            ;;
        2)
            echo "Removing orphaned packages..."
            sudo apt-get autoremove -y
            print_success "Orphaned packages removed"
            ;;
        3)
            echo "Emptying trash..."
            rm -rf "$HOME/.local/share/Trash/files/"* "$HOME/.local/share/Trash/info/"*
            print_success "Trash emptied"
            ;;
        4)
            echo "Clearing thumbnail cache..."
            rm -rf "$HOME/.cache/thumbnails/"*
            print_success "Thumbnail cache cleared"
            ;;
        5)
            echo "Cleaning journal logs..."
            sudo journalctl --vacuum-time=7d
            print_success "Old journal logs cleaned"
            ;;
        6)
            echo "Removing old kernels..."
            sudo apt-get autoremove --purge -y
            print_success "Old kernels removed"
            ;;
        7)
            echo "Performing all cleanup operations..."
            sudo apt-get clean
            sudo apt-get autoremove --purge -y
            rm -rf "$HOME/.local/share/Trash/files/"* "$HOME/.local/share/Trash/info/"*
            rm -rf "$HOME/.cache/thumbnails/"*
            sudo journalctl --vacuum-time=7d
            print_success "All cleanup operations completed"
            ;;
        0)
            echo "Exiting..."
            ;;
        *)
            print_error "Invalid choice"
            ;;
    esac
}

# Main menu
show_menu() {
    echo -e "\n${BLUE}╔═══════════════════════════════════════════════╗${NC}"
    echo -e "${BLUE}║  Linux Mint Maintenance & Cleanup Script     ║${NC}"
    echo -e "${BLUE}╚═══════════════════════════════════════════════╝${NC}\n"

    echo "Choose an option:"
    echo ""
    echo "1) Run full system scan (discovery mode)"
    echo "2) Interactive cleanup"
    echo "3) Quick cleanup (safe operations)"
    echo "0) Exit"
    echo ""
    read -p "Enter choice: " main_choice

    case $main_choice in
        1)
            check_permissions
            check_disk_usage
            check_apt_cache
            check_orphaned_packages
            check_journal_logs
            check_log_files
            check_trash
            check_thumbnails
            check_browser_cache
            check_temp_files
            check_broken_symlinks
            check_old_kernels
            check_updates

            echo -e "\n${GREEN}Scan complete!${NC}"
            echo -e "Run option 2 for interactive cleanup or option 3 for quick cleanup.\n"
            ;;
        2)
            interactive_cleanup
            ;;
        3)
            echo "Running quick cleanup (trash + thumbnails)..."
            rm -rf "$HOME/.local/share/Trash/files/"* "$HOME/.local/share/Trash/info/"*
            rm -rf "$HOME/.cache/thumbnails/"*
            print_success "Quick cleanup complete"
            ;;
        0)
            echo "Goodbye!"
            exit 0
            ;;
        *)
            print_error "Invalid choice"
            ;;
    esac
}

# Run main menu
show_menu
