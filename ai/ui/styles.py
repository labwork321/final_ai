
DARK_THEME = """
QMainWindow {
    background-color: #1e1e1e;
}

QWidget {
    font-family: 'Segoe UI', sans-serif;
    color: #ecf0f1;
}

/* Panels */
QFrame#Panel {
    background-color: #252526;
    border-radius: 10px;
    border: 1px solid #3e3e42;
}

/* Headers */
QLabel#Header {
    font-size: 18px;
    font-weight: bold;
    color: #3498db;
    padding: 5px;
}

QLabel#SubHeader {
    font-size: 14px;
    color: #bdc3c7;
}

/* Buttons */
QPushButton {
    background-color: #0e639c;
    color: white;
    border: none;
    padding: 8px 16px;
    border-radius: 5px;
    font-weight: bold;
}

QPushButton:hover {
    background-color: #1177bb;
}

QPushButton:pressed {
    background-color: #094770;
}

QPushButton#Desctructive {
    background-color: #c0392b;
}

/* Gauges / Progress */
QProgressBar {
    border: 1px solid #3e3e42;
    border-radius: 5px;
    text-align: center;
    background-color: #2d2d30;
}

QProgressBar::chunk {
    background-color: #27ae60;
    width: 20px;
}

/* Verdict Labels */
QLabel#VerdictAuthentic {
    color: #2ecc71;
    font-weight: bold;
    font-size: 16px;
    background-color: rgba(46, 204, 113, 0.1);
    border: 1px solid #2ecc71;
    border-radius: 4px;
    padding: 4px;
}

QLabel#VerdictFake {
    color: #e74c3c;
    font-weight: bold;
    font-size: 16px;
    background-color: rgba(231, 76, 60, 0.1);
    border: 1px solid #e74c3c;
    border-radius: 4px;
    padding: 4px;
}
QLabel#VerdictUncertain {
    color: #f39c12;
    font-weight: bold;
    font-size: 16px;
    background-color: rgba(243, 156, 18, 0.1);
    border: 1px solid #f39c12;
    border-radius: 4px;
    padding: 4px;
}
"""
