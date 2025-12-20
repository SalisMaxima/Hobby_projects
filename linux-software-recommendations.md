# Linux Mint Software Recommendations

A curated list of recommended software for Linux Mint with installation commands.

---

## Screenshot & Screen Recording

### Flameshot - Advanced Screenshot Tool
```bash
sudo apt install flameshot
```
**Description:** Powerful screenshot utility with built-in annotation, arrows, blur, and instant editing. Much better than the default screenshot tool.

**Usage:** `flameshot gui` or set keyboard shortcut

---

### Peek - GIF Screen Recorder
```bash
sudo apt install peek
```
**Description:** Simple animated GIF screen recorder with an easy-to-use interface. Perfect for creating quick demos or tutorials.

---

## Productivity & Organization

### Ulauncher - Application Launcher
```bash
sudo apt install ulauncher
```
**Description:** Fast application launcher for Linux. Search apps, files, calculate, run shell commands. Similar to macOS Spotlight or Windows PowerToys Run.

---

### Joplin - Note Taking & To-Do
```bash
wget -O - https://raw.githubusercontent.com/laurent22/joplin/dev/Joplin_install_and_update.sh | bash
```
**Description:** Open-source note-taking and to-do application with markdown support, encryption, and synchronization capabilities.

---

### KeePassXC - Password Manager
```bash
sudo apt install keepassxc
```
**Description:** Secure, open-source password manager. Stores passwords encrypted locally. Cross-platform and has browser integration.

---

## Internet & Communication

### qBittorrent - Torrent Client
```bash
sudo apt install qbittorrent
```
**Description:** Open-source BitTorrent client. Clean interface, no ads, built-in search, IP filtering, and RSS support.

---

### Remmina - Remote Desktop Client
```bash
sudo apt install remmina remmina-plugin-rdp remmina-plugin-vnc
```
**Description:** Feature-rich remote desktop client supporting RDP, VNC, SSH, and more protocols. Essential for system administrators.

---

## Media & Graphics

### Pinta - Simple Image Editor
```bash
sudo apt install pinta
```
**Description:** Simple yet powerful image editing tool. Think Paint.NET for Linux. Great for quick edits without GIMP's complexity.

---

### Calibre - eBook Manager
```bash
sudo apt install calibre
```
**Description:** Complete e-book library management. Convert between formats, organize books, sync to e-readers, read books on your PC.

---

## System Utilities

### Guake - Drop-down Terminal
```bash
sudo apt install guake
```
**Description:** Drop-down terminal inspired by Quake console. Press F12 to instantly access terminal from anywhere. Highly customizable.

---

### Variety - Wallpaper Changer
```bash
sudo apt install variety
```
**Description:** Automatic wallpaper changer with sources from multiple providers. Schedule changes, apply effects, and manage favorites.

---

### Neofetch - System Information
```bash
sudo apt install neofetch
```
**Description:** Command-line system information tool. Displays OS, kernel, CPU, GPU, RAM, and more with your distro's ASCII logo. Great for screenshots.

**Usage:** Just type `neofetch`

---

## Quick Install Commands

### Install All Recommended Software
```bash
# Screenshot & Recording
sudo apt install flameshot peek -y

# Productivity
sudo apt install ulauncher keepassxc -y

# Internet
sudo apt install qbittorrent remmina remmina-plugin-rdp remmina-plugin-vnc -y

# Media & Graphics
sudo apt install pinta calibre -y

# System Utilities
sudo apt install guake variety neofetch -y

# Joplin (separate install)
wget -O - https://raw.githubusercontent.com/laurent22/joplin/dev/Joplin_install_and_update.sh | bash
```

### Install Individual Categories
```bash
# Screenshots only
sudo apt install flameshot peek -y

# Productivity tools only
sudo apt install ulauncher keepassxc -y

# Media tools only
sudo apt install pinta calibre -y
```

---

## Post-Installation Tips

1. **Flameshot**: Set custom keyboard shortcut in System Settings → Keyboard → Shortcuts
   - Command: `flameshot gui`
   - Suggested shortcut: `Print Screen`

2. **Ulauncher**: Launch on startup and set hotkey (default: `Ctrl+Space`)

3. **Guake**: Enable "Start Guake at login" in preferences

4. **KeePassXC**: Enable browser integration for Firefox/Chrome in settings

5. **Variety**: Configure wallpaper sources and change interval in preferences

---

## Alternative Software

If you want alternatives to the above:

- **Albert** instead of Ulauncher: `sudo apt install albert`
- **Tilix** instead of Guake: `sudo apt install tilix`
- **Transmission** instead of qBittorrent: `sudo apt install transmission`
- **Bitwarden** instead of KeePassXC: Use AppImage from bitwarden.com

---

**Last Updated:** 2025-12-20
