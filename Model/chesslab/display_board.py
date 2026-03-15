import pygame, chess
import chess.engine
import numpy as np
import tensorflow as tf
from pathlib import Path
import random
import json
import os

from engine import ChessEngine
from mcts_engine import MCTSChessEngine

pygame.init()

# Initial window dimensions
INITIAL_BOARD_SIZE = 1024
INITIAL_RIGHT_PADDING = 450

# Current window dimensions (will be updated on resize)
BOARD_SIZE = INITIAL_BOARD_SIZE
RIGHT_PADDING = INITIAL_RIGHT_PADDING

PANEL_X = BOARD_SIZE
PANEL_W = RIGHT_PADDING

PANEL_MARGIN = 20
LINE_H = 30

SQ = BOARD_SIZE // 8

little_font = pygame.font.SysFont('segoe ui', 16)
medium_font = pygame.font.SysFont('segoe ui', 24)
large_font = pygame.font.SysFont('segoe ui', 36)

# Create resizable window
screen = pygame.display.set_mode((BOARD_SIZE + RIGHT_PADDING, BOARD_SIZE), pygame.RESIZABLE)
pygame.display.set_caption("Chess Engine Match Manager")
clock = pygame.time.Clock()

# Fullscreen state
is_fullscreen = False

board = chess.Board(fen='3r1rk1/1pp2ppp/p3bn2/PN6/2qP4/4PB2/1P4PP/R2Q1RK1 w - - 0 18')

# Available model
AVAILABLE_MODELS = [
    {
        "name": "Small Model 3.5M",
        "path": "Model/Model_Training/Models/chess_128f_10b_3500k/savedmodel_linux_export",
        "short_name": "Small Model",
        "type": "neural"
    },
    {
        "name": "Large Model 3.5M",
        "path": "Model/Model_Training/Models/chess_256f_20b_3500k/savedmodel_linux_export",
        "short_name": "Large Model",
        "type": "neural"
    },
    {
        "name": "Small Model 10M",
        "path": "Model/Model_Training/Models/chess_128f_10b_10M/savedmodel_linux_export",
        "short_name": "Small Model - 10M",
        "type": "neural"
    },
    {
        "name": "Small Model 10M mcts",
        "path": "Model/Model_Training/Models/chess_128f_10b_10M/savedmodel_linux_export",
        "short_name": "Small Model - 10M (MCTS)",
        "type": "mcts"
    },
    {
        "name": "Stockfish - 1800 ELO",
        "path": "stockfish/stockfish-windows-x86-64-avx2.exe",
        "short_name": "Stockfish - 1800 ELO",
        "type": "Stockfish - 1800 ELO"
    },
    {
        "name": "Stockfish - 1400 ELO",
        "path": "stockfish/stockfish-windows-x86-64-avx2.exe",
        "short_name": "Stockfish - 1400 ELO",
        "type": "Stockfish - 1400 ELO"
    },
    {
        "name": "Stockfish - 1000 ELO",
        "path": "stockfish/stockfish-windows-x86-64-avx2.exe",
        "short_name": "Stockfish - 1000 ELO",
        "type": "Stockfish - 1000 ELO"
    },
    {
        "name": "Stockfish - 800 ELO",
        "path": "stockfish/stockfish-windows-x86-64-avx2.exe",
        "short_name": "Stockfish - 800 ELO",
        "type": "Stockfish - 800 ELO"
    },
    {
        "name": "Stockfish - 400 ELO",
        "path": "stockfish/stockfish-windows-x86-64-avx2.exe",
        "short_name": "Stockfish - 400 ELO",
        "type": "Stockfish - 400 ELO"
    },
]

class EngineWrapper:
    """Wrapper class that handles both neural network engines and Stockfish"""
    def __init__(self, model_config):
        self.model_type = model_config.get("type", "neural")
        self.path = model_config["path"]
        
        if self.model_type == "Stockfish - 1800 ELO":
 
            self.stockfish_engine = chess.engine.SimpleEngine.popen_uci(self.path)
            self.stockfish_engine.configure({"UCI_LimitStrength": True, "UCI_Elo": 1800})
            self.time_limit = chess.engine.Limit(time=0.1)

        elif self.model_type == "Stockfish - 1400 ELO":

            self.stockfish_engine = chess.engine.SimpleEngine.popen_uci(self.path)
            self.stockfish_engine.configure({"UCI_LimitStrength": True, "UCI_Elo": 1400})
            self.time_limit = chess.engine.Limit(time=0.1)

        elif self.model_type == "Stockfish - 1000 ELO":

            self.stockfish_engine = chess.engine.SimpleEngine.popen_uci(self.path)
            self.stockfish_engine.configure({"Skill Level": 1})
            self.time_limit = chess.engine.Limit(time=0.1)

        elif self.model_type == "Stockfish - 800 ELO":

            self.stockfish_engine = chess.engine.SimpleEngine.popen_uci(self.path)
            self.stockfish_engine.configure({"Skill Level": 0})
            self.time_limit = chess.engine.Limit(time=0.1)

        elif self.model_type == "Stockfish - 400 ELO":

            self.stockfish_engine = chess.engine.SimpleEngine.popen_uci(self.path)
            self.stockfish_engine.configure({"Skill Level": 0})
            self.time_limit = chess.engine.Limit(time=0.05, depth=3)

        elif self.model_type == "mcts":
            self.neural_engine = MCTSChessEngine(self.path, verbose=False)

        else:
            # Initialize neural network model
            self.neural_engine = ChessEngine(self.path)
    
    def get_best_move(self, board, return_prob=True):
        """Get best move from the engine"""
        if "Stockfish" in self.model_type:
            result = self.stockfish_engine.play(board, self.time_limit)
            move = result.move
            if return_prob:
                return move, 1.0
            return move
        elif self.model_type == "mcts":
            move = self.neural_engine.get_best_move_mcts(board, iterations=1000, use_nn=True, batch_size=64)
            if return_prob:
                return move, 1.0
            return move
        else:
            return self.neural_engine.get_best_move(board, return_prob=return_prob)
    
    def close(self):
        """Clean up engine resources"""
        if "Stockfish" in self.model_type:
            self.stockfish_engine.quit()

class Button:
    def __init__(self, x, y, width, height, text, font):
        self.rect = pygame.Rect(x, y, width, height)
        self.text = text
        self.font = font
        self.color = (70, 70, 70)
        self.hover_color = (100, 100, 100)
        self.text_color = (255, 255, 255)
        self.is_hovered = False
        
    def draw(self, surface):
        color = self.hover_color if self.is_hovered else self.color
        pygame.draw.rect(surface, color, self.rect, border_radius=5)
        pygame.draw.rect(surface, (150, 150, 150), self.rect, 2, border_radius=5)
        
        text_surf = self.font.render(self.text, True, self.text_color)
        text_rect = text_surf.get_rect(center=self.rect.center)
        surface.blit(text_surf, text_rect)
        
    def handle_event(self, event):
        if event.type == pygame.MOUSEMOTION:
            self.is_hovered = self.rect.collidepoint(event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1 and self.is_hovered:
                return True
        return False

class Dropdown:
    def __init__(self, x, y, width, height, options, font, label):
        self.rect = pygame.Rect(x, y, width, height)
        self.options = options
        self.font = font
        self.label = label
        self.selected_index = 0
        self.is_open = False
        self.option_rects = []
        
    def draw(self, surface):
        # Draw label
        label_surf = self.font.render(self.label, True, (255, 255, 255))
        surface.blit(label_surf, (self.rect.x, self.rect.y - 30))
        
        # Draw main box
        pygame.draw.rect(surface, (60, 60, 60), self.rect, border_radius=5)
        pygame.draw.rect(surface, (150, 150, 150), self.rect, 2, border_radius=5)
        
        # Draw selected option
        selected_text = self.options[self.selected_index]["name"]
        text_surf = self.font.render(selected_text, True, (255, 255, 255))
        text_rect = text_surf.get_rect(midleft=(self.rect.x + 10, self.rect.centery))
        
        # Truncate if too long
        if text_rect.width > self.rect.width - 40:
            while text_rect.width > self.rect.width - 40 and len(selected_text) > 3:
                selected_text = selected_text[:-4] + "..."
                text_surf = self.font.render(selected_text, True, (255, 255, 255))
                text_rect = text_surf.get_rect(midleft=(self.rect.x + 10, self.rect.centery))
        
        surface.blit(text_surf, text_rect)
        
        # Draw arrow
        arrow = "▼" if not self.is_open else "▲"
        arrow_surf = self.font.render(arrow, True, (255, 255, 255))
        surface.blit(arrow_surf, (self.rect.right - 30, self.rect.y + 5))
        
        # Draw dropdown options if open
        if self.is_open:
            self.option_rects = []
            for i, option in enumerate(self.options):
                option_rect = pygame.Rect(self.rect.x, self.rect.bottom + i * 40, self.rect.width, 40)
                self.option_rects.append(option_rect)
                
                color = (80, 80, 80) if i == self.selected_index else (60, 60, 60)
                pygame.draw.rect(surface, color, option_rect)
                pygame.draw.rect(surface, (150, 150, 150), option_rect, 1)
                
                option_text = option["name"]
                option_surf = self.font.render(option_text, True, (255, 255, 255))
                option_text_rect = option_surf.get_rect(midleft=(option_rect.x + 10, option_rect.centery))
                
                # Truncate if too long
                if option_text_rect.width > option_rect.width - 20:
                    while option_text_rect.width > option_rect.width - 20 and len(option_text) > 3:
                        option_text = option_text[:-4] + "..."
                        option_surf = self.font.render(option_text, True, (255, 255, 255))
                        option_text_rect = option_surf.get_rect(midleft=(option_rect.x + 10, option_rect.centery))
                
                surface.blit(option_surf, option_text_rect)
    
    def handle_event(self, event):
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.rect.collidepoint(event.pos):
                self.is_open = not self.is_open
                return True
            elif self.is_open:
                for i, option_rect in enumerate(self.option_rects):
                    if option_rect.collidepoint(event.pos):
                        self.selected_index = i
                        self.is_open = False
                        return True
                self.is_open = False
        return False
    
    def get_selected(self):
        return self.options[self.selected_index]

def show_model_selection_menu():
    """Show menu for selecting models"""
    global screen, is_fullscreen
    
    menu_running = True
    
    center_x = (BOARD_SIZE + RIGHT_PADDING) // 2
    engine1_dropdown = Dropdown(
        center_x - 500, 300, 300, 50,
        AVAILABLE_MODELS, medium_font, "Engine 1:"
    )
    engine2_dropdown = Dropdown(
        center_x + 200, 300, 300, 50,
        AVAILABLE_MODELS, medium_font, "Engine 2:"
    )
    
    # Default: Small is engine1, Large is engine2
    engine2_dropdown.selected_index = 1 if len(AVAILABLE_MODELS) > 1 else 0
    
    # Create start button
    start_button = Button(
        center_x - 150, 295, 300, 60,
        "Start Simulation", large_font
    )
    
    while menu_running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                exit()
            
            if event.type == pygame.VIDEORESIZE:
                update_dimensions(event.w, event.h)
                if not is_fullscreen:
                    screen = pygame.display.set_mode((BOARD_SIZE + RIGHT_PADDING, BOARD_SIZE), pygame.RESIZABLE)
            
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_F11:
                    toggle_fullscreen()
            
            engine1_dropdown.handle_event(event)
            engine2_dropdown.handle_event(event)
            
            if start_button.handle_event(event):
                menu_running = False
        
        # Draw menu
        screen.fill((30, 30, 30))
        
        # Title
        title_surf = large_font.render("Chess Engine Match Manager", True, (255, 255, 255))
        title_rect = title_surf.get_rect(center=(center_x, 150))
        screen.blit(title_surf, title_rect)
        
        # Subtitle
        subtitle_surf = medium_font.render("Engines will alternate colors each game", True, (200, 200, 200))
        subtitle_rect = subtitle_surf.get_rect(center=(center_x, 200))
        screen.blit(subtitle_surf, subtitle_rect)
        
        # Draw UI elements
        engine1_dropdown.draw(screen)
        engine2_dropdown.draw(screen)
        start_button.draw(screen)
        
        # Instructions
        instructions = [
            "Controls:",
            "F11 - Toggle Fullscreen",
            "Space - Toggle Autoplay",
            "→ - Show Move / Execute Move",
            "← - Previous Move",
            "S - Toggle Autoplay Speed",
            "A - Toggle Arrow Preview Delay",
            "",
            "Green arrow = Current move",
            "Blue arrow = Predicted response",
            "",
            "Manual mode: Press → twice",
            "(once to show, once to execute)"
        ]
        y_offset = 400
        for instruction in instructions:
            inst_surf = little_font.render(instruction, True, (150, 150, 150))
            inst_rect = inst_surf.get_rect(center=(center_x, y_offset))
            screen.blit(inst_surf, inst_rect)
            y_offset += 25
        
        pygame.display.flip()
        clock.tick(60)
    
    return engine1_dropdown.get_selected(), engine2_dropdown.get_selected()

def toggle_fullscreen():
    global is_fullscreen, screen
    is_fullscreen = not is_fullscreen
    if is_fullscreen:
        screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        info = pygame.display.Info()
        update_dimensions(info.current_w, info.current_h)
    else:
        screen = pygame.display.set_mode((INITIAL_BOARD_SIZE + INITIAL_RIGHT_PADDING, INITIAL_BOARD_SIZE), pygame.RESIZABLE)
        update_dimensions(INITIAL_BOARD_SIZE + INITIAL_RIGHT_PADDING, INITIAL_BOARD_SIZE)

def update_dimensions(width, height):
    """Update all size-dependent variables when window is resized"""
    global BOARD_SIZE, RIGHT_PADDING, PANEL_X, PANEL_W, SQ
    
    # Keep a 70/30 split between board and panel
    BOARD_SIZE = min(width * 0.7, height)
    BOARD_SIZE = int(BOARD_SIZE)
    RIGHT_PADDING = int(width - BOARD_SIZE)
    
    # Ensure minimum sizes
    if BOARD_SIZE < 400:
        BOARD_SIZE = 400
    if RIGHT_PADDING < 200:
        RIGHT_PADDING = 200
    
    PANEL_X = BOARD_SIZE
    PANEL_W = RIGHT_PADDING
    SQ = BOARD_SIZE // 8

def load_piece_images():
    pieces = {}
    piece_codes = ["wp", "wn", "wb", "wr", "wq", "wk",
                   "bp", "bn", "bb", "br", "bq", "bk"]

    for code in piece_codes:
        img = pygame.image.load(f"Model/chesslab/assets/{code}.png").convert_alpha()
        # Don't scale here - we'll scale dynamically in draw_board
        pieces[code] = img

    return pieces

def square_to_pixel(square):
    """Convert chess square to pixel coordinates (center of square)"""
    file = chess.square_file(square)
    rank = chess.square_rank(square)
    x = file * SQ + SQ // 2
    y = (7 - rank) * SQ + SQ // 2
    return (x, y)

def draw_arrow(from_square, to_square, color=(50, 150, 50), width=None):
    """Draw an arrow from one square to another"""
    if width is None:
        width = max(3, int(SQ * 0.15))  # Scale arrow width with board size
    
    start_pos = square_to_pixel(from_square)
    end_pos = square_to_pixel(to_square)
    
    # Calculate arrow direction
    dx = end_pos[0] - start_pos[0]
    dy = end_pos[1] - start_pos[1]
    distance = (dx**2 + dy**2)**0.5
    
    if distance == 0:
        return
    
    # Normalize direction
    dx /= distance
    dy /= distance
    
    arrowhead_length = SQ * 0.4
    arrowhead_width = SQ * 0.25
    
    arrow_start = (start_pos[0] + dx * SQ * 0.25, start_pos[1] + dy * SQ * 0.25)
    arrow_end = (end_pos[0] - dx * SQ * 0.25, end_pos[1] - dy * SQ * 0.25)
    
    line_end = (arrow_end[0] - dx * arrowhead_length * 0.7, 
                arrow_end[1] - dy * arrowhead_length * 0.7)
    
    # Draw main line (shortened to not overlap with arrowhead)
    pygame.draw.line(screen, color, arrow_start, line_end, width)
    
    # Calculate perpendicular vector
    perp_x = -dy
    perp_y = dx
    
    # Arrowhead points
    tip = arrow_end
    left = (arrow_end[0] - dx * arrowhead_length + perp_x * arrowhead_width,
            arrow_end[1] - dy * arrowhead_length + perp_y * arrowhead_width)
    right = (arrow_end[0] - dx * arrowhead_length - perp_x * arrowhead_width,
             arrow_end[1] - dy * arrowhead_length - perp_y * arrowhead_width)
    
    pygame.draw.polygon(screen, color, [tip, left, right])

def draw_board():
    colors = [(235,209,166),(165,117,81)]
    highlight_from = (170, 162, 58)  # Darker yellow-green for "from" square
    highlight_to = (205, 210, 106)   # Lighter yellow-green for "to" square
    
    # Get last move if it exists
    last_move = None
    if len(board.move_stack) > 0:
        last_move = board.peek()
    
    for r in range(8):
        for c in range(8):
            square_index = chess.square(c, 7-r)
            color = colors[(r+c)%2]
            
            # Check if this square should be highlighted
            if last_move:
                if square_index == last_move.from_square:
                    color = highlight_from
                elif square_index == last_move.to_square:
                    color = highlight_to
            
            pygame.draw.rect(screen, color, (c*SQ, r*SQ, SQ, SQ))
            piece = board.piece_at(square_index)
            if piece:
                code = f"{'w' if piece.color == chess.WHITE else 'b'}{piece.symbol().lower()}"
                # Scale piece image to current square size
                scaled_piece = pygame.transform.smoothscale(pieces[code], (SQ, SQ))
                screen.blit(scaled_piece, (c*SQ, r*SQ))
    
    # Draw arrows for moves
    global move, preview_next_move
    
    # Draw the predicted NEXT move (opponent's response) first with a blue, thinner arrow
    # This shows what the opponent is planning to do in response
    if preview_next_move and move and move in board.legal_moves:
        # Make a temporary board to show where the preview move would be
        temp_board = board.copy()
        temp_board.push(move)
        if preview_next_move in temp_board.legal_moves:
            draw_arrow(preview_next_move.from_square, preview_next_move.to_square, 
                      color=(100, 140, 220), width=int(max(2, SQ * 0.10)))  # Blue, thinner
    
    # Draw the CURRENT move arrow on top (green, thicker and more prominent)
    # This shows the move that's about to be executed
    if move and move in board.legal_moves:
        draw_arrow(move.from_square, move.to_square, color=(80, 200, 120), width=None)  # Green, thick

def draw_panel():
    pygame.draw.rect(screen, (30, 30, 30), (PANEL_X, 0, PANEL_W, BOARD_SIZE))
    
    # Scale font sizes based on panel width
    font_scale = min(1.0, PANEL_W / INITIAL_RIGHT_PADDING)
    large_size = int(36 * font_scale)
    medium_size = int(24 * font_scale)
    small_size = int(16 * font_scale)
    tiny_size = int(14 * font_scale)
    
    scaled_large_font = pygame.font.SysFont('arial', large_size)
    scaled_medium_font = pygame.font.SysFont('arial', medium_size)
    scaled_small_font = pygame.font.SysFont('arial', small_size)
    scaled_tiny_font = pygame.font.SysFont('arial', tiny_size)
    
    margin = int(PANEL_MARGIN * font_scale)
    
    # Calculate total content height first
    content_height = 0
    content_height += scaled_large_font.get_height() + margin  # Title
    content_height += scaled_medium_font.get_height() + margin  # Game counter
    content_height += scaled_medium_font.get_height() + margin // 2  # Engine 1
    content_height += scaled_medium_font.get_height() + margin // 2  # vs
    content_height += scaled_medium_font.get_height() + margin * 2  # Engine 2
    content_height += scaled_medium_font.get_height() + margin * 2  # Score
    content_height += scaled_medium_font.get_height() + margin  # Confidence title
    content_height += scaled_medium_font.get_height() + margin * 2  # Confidence values
    content_height += scaled_medium_font.get_height() + margin // 2  # Draw reasons title
    content_height += len(draw_reasons) * (scaled_tiny_font.get_height() + margin // 4)  # Draw reasons
    content_height += margin * 2  # Spacing before controls
    content_height += scaled_medium_font.get_height() + margin // 2  # Controls title
    content_height += 6 * (scaled_tiny_font.get_height() + margin // 4)  # 6 control lines
    content_height += margin  # Spacing before legend
    content_height += 2 * (scaled_tiny_font.get_height() + margin // 4)  # 2 legend lines
    
    # Center content vertically
    y = (BOARD_SIZE - content_height) // 2

    title_surf = scaled_large_font.render("Match Manager", True, (255,255,255))
    screen.blit(title_surf, (PANEL_X + (PANEL_W - title_surf.get_width()) // 2, y))
    y += title_surf.get_height() + margin

    game_counter_surf = scaled_medium_font.render(
        f"Game {engine1_wins + engine2_wins + draws + 1}/1000", True, (255,255,255)
    )
    screen.blit(game_counter_surf, (PANEL_X + (PANEL_W - game_counter_surf.get_width()) // 2, y))
    y += game_counter_surf.get_height() + margin

    # Show engine names
    engine1_label = f"{engine1_name}"
    engine1_surf = scaled_medium_font.render(engine1_label, True, (200,200,200))
    screen.blit(engine1_surf, (PANEL_X + (PANEL_W - engine1_surf.get_width()) // 2, y))
    y += engine1_surf.get_height() + margin // 2

    vs_surf = scaled_medium_font.render(f"vs", True, (200,200,200))
    screen.blit(vs_surf, (PANEL_X + (PANEL_W - vs_surf.get_width()) // 2, y))
    y += vs_surf.get_height() + margin // 2

    engine2_label = f"{engine2_name}"
    engine2_surf = scaled_medium_font.render(engine2_label, True, (200,200,200))
    screen.blit(engine2_surf, (PANEL_X + (PANEL_W - engine2_surf.get_width()) // 2, y))
    y += engine2_surf.get_height() + margin * 2

    score_surf = scaled_medium_font.render(
        f"Score: {engine1_wins} - {engine2_wins} (Draws: {draws})", True, (200,200,200)
    )
    screen.blit(score_surf, (PANEL_X + (PANEL_W - score_surf.get_width()) // 2, y))
    y += score_surf.get_height() + margin * 2

    # Average confidence
    avg_engine1_conf = (sum(engine1_confidences) / len(engine1_confidences)) if engine1_confidences else 0.0
    avg_engine2_conf = (sum(engine2_confidences) / len(engine2_confidences)) if engine2_confidences else 0.0

    conf_title_surf = scaled_medium_font.render("Average Confidence", True, (255,255,255))
    screen.blit(conf_title_surf, (PANEL_X + (PANEL_W - conf_title_surf.get_width()) // 2, y))
    y += conf_title_surf.get_height() + margin

    conf_surf = scaled_medium_font.render(
        f"E1: {avg_engine1_conf*100:.1f}% - E2: {avg_engine2_conf*100:.1f}%", True, (200,200,200)
    )
    screen.blit(conf_surf, (PANEL_X + (PANEL_W - conf_surf.get_width()) // 2, y))
    y += conf_surf.get_height() + margin * 2

    draw_reasons_surf = scaled_medium_font.render("Draw Reasons:", True, (255,255,255))
    screen.blit(draw_reasons_surf, (PANEL_X + (PANEL_W - draw_reasons_surf.get_width()) // 2, y))
    y += draw_reasons_surf.get_height() + margin // 2
    for reason, count in draw_reasons.items():
        reason_surf = scaled_tiny_font.render(f"{reason.replace('_', ' ').title()}: {count}", True, (200,200,200))
        screen.blit(reason_surf, (PANEL_X + (PANEL_W - reason_surf.get_width()) // 2, y))
        y += reason_surf.get_height() + margin // 4

    # Add some spacing before controls
    y += margin * 2

    # Key bindings section
    controls_title_surf = scaled_medium_font.render("Controls:", True, (255,255,255))
    screen.blit(controls_title_surf, (PANEL_X + (PANEL_W - controls_title_surf.get_width()) // 2, y))
    y += controls_title_surf.get_height() + margin // 2

    controls = [
        "F11 - Fullscreen",
        "Space - Toggle Autoplay",
        "→ - Show/Execute Move",
        "← - Previous Move",
        "S - Toggle Speed",
        "A - Toggle Arrow Delay",
    ]
    
    for control in controls:
        control_surf = scaled_tiny_font.render(control, True, (180, 180, 180))
        screen.blit(control_surf, (PANEL_X + (PANEL_W - control_surf.get_width()) // 2, y))
        y += control_surf.get_height() + margin // 4
    
    # Add spacing
    y += margin
    
    # Legend
    legend = [
        "Green arrow = Current move",
        "Blue arrow = Next response",
    ]
    
    for legend_text in legend:
        legend_surf = scaled_tiny_font.render(legend_text, True, (150, 150, 150))
        screen.blit(legend_surf, (PANEL_X + (PANEL_W - legend_surf.get_width()) // 2, y))
        y += legend_surf.get_height() + margin // 4

# Show model selection menu
engine1_model, engine2_model = show_model_selection_menu()

print(f"Loading models...")
print(f"Engine 1: {engine1_model['name']}")
print(f"Engine 2: {engine2_model['name']}")

# Load engines based on selection using the wrapper
engine1 = EngineWrapper(engine1_model)
engine2 = EngineWrapper(engine2_model)

engine1_name = engine1_model["short_name"]
engine2_name = engine2_model["short_name"]

pieces = load_piece_images()

positions = []
with open("Model/similar_positions.jsonl") as f:
    for line in f:
        positions.append(json.loads(line)["fen"])
print(f"Loaded {len(positions)} positions.")
random.shuffle(positions)

engine1_wins = 0  # Engine 1 wins
engine2_wins = 0  # Engine 2 wins
draws = 0

draw_reasons = {
    "stalemate": 0,
    "insufficient_material": 0,
    "fivefold": 0,
    "seventyfive_move": 0,
    "other_draw": 0,
}

engine1_confidences = []  # Engine 1 confidences
engine2_confidences = []  # Engine 2 confidences

autoplay = False
AUTOPLAY_DELAY_MS = 0
last_autoplay_time = pygame.time.get_ticks()

# Move preview settings
MOVE_PREVIEW_DELAY_MS = 500  # Show arrow for 500ms before executing move
move = None
move_preview_start_time = None
preview_next_move = None  # The opponent's predicted response

pos_idx = 0
board.set_fen(positions[pos_idx])
move_history = []
game_counted = False

engine1_is_black = False  # Track which color engine1 is playing

def get_auto_draw_reason(board):
    if board.is_stalemate():
        return "stalemate"
    if board.is_insufficient_material():
        return "insufficient_material"
    if board.is_fivefold_repetition():
        return "fivefold"
    if board.is_seventyfive_moves():
        return "seventyfive_move"
    return "other_draw"

def count_result_once():
    global engine1_wins, engine2_wins, draws, game_counted
    if game_counted:
        return
    if not board.is_game_over():
        return

    res = board.result()
    if res == "1-0":  # White wins
        if not engine1_is_black:
            engine1_wins += 1  # Engine 1 was white
        else:
            engine2_wins += 1  # Engine 2 was white
    elif res == "0-1":  # Black wins
        if not engine1_is_black:
            engine2_wins += 1  # Engine 2 was black
        else:
            engine1_wins += 1  # Engine 1 was black
    elif res == "1/2-1/2":
        draws += 1
        draw_reasons[get_auto_draw_reason(board)] += 1

    game_counted = True

def next_position():
    global pos_idx, move_history, move, game_counted, move_preview_start_time, preview_next_move, engine1_is_black
    engine1_is_black = not engine1_is_black 
    pos_idx = (pos_idx + 1) % len(positions)
    board.set_fen(positions[pos_idx])
    move_history = []
    move = None
    game_counted = False
    move_preview_start_time = None
    preview_next_move = None

def advance_move():
    global move, preview_next_move

    if board.is_game_over():
        count_result_once()
        return

    if move_history and len(board.move_stack) < len(move_history):
        move = move_history[len(board.move_stack)]
        # Also get the next move from history if available
        if len(board.move_stack) + 1 < len(move_history):
            preview_next_move = move_history[len(board.move_stack) + 1]
        else:
            preview_next_move = None
        return

    # Determine which engine to use based on color and swap state
    if board.turn == chess.WHITE:
        if engine1_is_black:
            move, prob = engine2.get_best_move(board, return_prob=True)
            engine2_confidences.append(prob)
        else:
            move, prob = engine1.get_best_move(board, return_prob=True)
            engine1_confidences.append(prob)
    else:  # BLACK's turn
        if engine1_is_black:
            move, prob = engine1.get_best_move(board, return_prob=True)
            engine1_confidences.append(prob)
        else:
            move, prob = engine2.get_best_move(board, return_prob=True)
            engine2_confidences.append(prob)
    
    move_history.append(move)
    
    # Calculate opponent's predicted response
    if not board.is_game_over():
        # Make a copy of the board to look ahead
        temp_board = board.copy()
        temp_board.push(move)
        
        if not temp_board.is_game_over():
            # Get opponent's best move
            if temp_board.turn == chess.WHITE:
                if engine1_is_black:
                    preview_next_move, _ = engine2.get_best_move(temp_board, return_prob=True)
                else:
                    preview_next_move, _ = engine1.get_best_move(temp_board, return_prob=True)
            else:
                if engine1_is_black:
                    preview_next_move, _ = engine1.get_best_move(temp_board, return_prob=True)
                else:
                    preview_next_move, _ = engine2.get_best_move(temp_board, return_prob=True)
        else:
            preview_next_move = None
    else:
        preview_next_move = None

running = True
try:
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.VIDEORESIZE:
                # Handle window resize
                update_dimensions(event.w, event.h)
                if not is_fullscreen:
                    screen = pygame.display.set_mode((BOARD_SIZE + RIGHT_PADDING, BOARD_SIZE), pygame.RESIZABLE)

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_F11:
                    toggle_fullscreen()

                elif event.key == pygame.K_SPACE:
                    autoplay = not autoplay

                elif event.key == pygame.K_RIGHT:
                    if move and move in board.legal_moves and move_preview_start_time is not None:
                        # If arrows are showing, execute the move immediately
                        board.push(move)
                        move = None
                        move_preview_start_time = None
                        preview_next_move = None
                        
                        if board.is_game_over():
                            count_result_once()
                    else:
                        # Calculate next move and show arrows
                        advance_move()
                        if move:
                            move_preview_start_time = pygame.time.get_ticks()

                elif event.key == pygame.K_LEFT:
                    if len(board.move_stack) > 0:
                        board.pop()
                        move = None
                        move_preview_start_time = None
                        preview_next_move = None

                elif event.key == pygame.K_s:
                    AUTOPLAY_DELAY_MS = 100 if AUTOPLAY_DELAY_MS == 0 else 0
                    print(f"Set autoplay delay to {AUTOPLAY_DELAY_MS} ms")
                
                elif event.key == pygame.K_a:
                    # Toggle arrow preview delay
                    if MOVE_PREVIEW_DELAY_MS == 500:
                        MOVE_PREVIEW_DELAY_MS = 0
                    elif MOVE_PREVIEW_DELAY_MS == 0:
                        MOVE_PREVIEW_DELAY_MS = 1000
                    else:
                        MOVE_PREVIEW_DELAY_MS = 500
                    print(f"Set arrow preview delay to {MOVE_PREVIEW_DELAY_MS} ms")

        now = pygame.time.get_ticks()
        
        # Autoplay logic
        if autoplay and (now - last_autoplay_time) >= AUTOPLAY_DELAY_MS:
            if board.is_game_over():
                count_result_once()
                next_position()
                last_autoplay_time = now
            elif move is None:
                # Calculate next move
                advance_move()
                if move:
                    move_preview_start_time = now
                last_autoplay_time = now

        # Execute move after preview delay (only in autoplay mode)
        if autoplay and move and move in board.legal_moves:
            if move_preview_start_time is None:
                # If no preview time set (shouldn't happen), execute immediately
                board.push(move)
                move = None
                move_preview_start_time = None
                preview_next_move = None
            elif (now - move_preview_start_time) >= MOVE_PREVIEW_DELAY_MS:
                # Preview time has elapsed, execute the move
                board.push(move)
                move = None
                move_preview_start_time = None
                preview_next_move = None

                if board.is_game_over():
                    count_result_once()
                    if autoplay:
                        next_position()

        if (engine1_wins + engine2_wins + draws) >= 1000:
            running = False
            print("Reached 1000 games, exiting.")
            print(f"Final Score: Engine1 {engine1_wins} - Engine2 {engine2_wins} (Draws: {draws})")

        draw_board()
        draw_panel()
        pygame.display.flip()
        clock.tick(240)

finally:
    # Clean up engine resources
    engine1.close()
    engine2.close()
    pygame.quit()