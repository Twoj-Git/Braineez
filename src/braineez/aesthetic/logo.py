
from bs4 import BeautifulSoup
from importlib.resources import files

def hex_to_ansi(hex_color):
    """Convert HTML hex color to ANSI 24-bit foreground color."""
    hex_color = hex_color.lstrip("#")

    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)

    return f"\033[38;2;{r};{g};{b}m"


def print_html_logo(html):
    """Print an HTML ASCII logo with its original colors."""

    soup = BeautifulSoup(html, "html.parser")
    pre = soup.find("pre")

    if pre is None:
        raise ValueError("No <pre> element found in HTML.")

    # Get background color from the <pre> element
    pre_style = pre.get("style", "")
    background = "#1b1b1b"

    for declaration in pre_style.split(";"):
        if ":" in declaration:
            key, value = declaration.split(":", 1)
            if key.strip() == "background":
                background = value.strip()

    bg = background.lstrip("#")
    r, g, b = int(bg[0:2], 16), int(bg[2:4], 16), int(bg[4:6], 16)

    background_ansi = f"\033[48;2;{r};{g};{b}m"
    reset = "\033[0m"

    # Preserve the individual span colors
    for element in pre.children:
        if element.name == "span":
            style = element.get("style", "")
            color = "#ff5f6d"

            for declaration in style.split(";"):
                if ":" in declaration:
                    key, value = declaration.split(":", 1)
                    if key.strip() == "color":
                        color = value.strip()

            print(
                background_ansi + hex_to_ansi(color)
                + element.get_text(),
                end=""
            )

        else:
            print(element.get_text() if hasattr(element, "get_text")
                  else str(element), end="")

    print(reset)



def print_logo():

    # Locate the resource inside the installed package
    logo_path = files("braineez.aesthetic").joinpath("fig/cli_banner.html")

    # Read its content
    html = logo_path.read_text(encoding="utf-8")

    # Your existing printing implementation
    print_html_logo(html)



if __name__ == "__main__":

    print_logo()