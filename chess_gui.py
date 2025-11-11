import pygame
import sys
import chess
import numpy as np
import time
import math

class ChessGUI:
    """
    象棋游戏图形用户界面类
    """
    def __init__(self, game, ai_player=None, screen_width=1000, screen_height=800, ai_vs_ai=False):
        """
        初始化GUI
        参数：
            game: ChessGame实例
            ai_player: AI玩家函数，接收游戏状态并返回移动
            screen_width: 屏幕宽度
            screen_height: 屏幕高度
            ai_vs_ai: 是否启用AI与AI对战模式
        """
        self.game = game
        self.ai_player = ai_player
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.ai_vs_ai = ai_vs_ai
        
        # 初始化Pygame
        pygame.init()
        self.screen = pygame.display.set_mode((screen_width, screen_height))
        pygame.display.set_caption("智能象棋游戏")
        
        # 设置字体
        self.font = pygame.font.SysFont("SimHei", 24)
        self.title_font = pygame.font.SysFont("SimHei", 36, bold=True)
        self.small_font = pygame.font.SysFont("SimHei", 18)
        
        # 棋盘尺寸
        self.board_size = min(screen_width - 250, screen_height) - 100  # 留出侧边栏空间
        self.square_size = self.board_size // 8
        self.board_offset_x = 50
        self.board_offset_y = (screen_height - self.board_size) // 2
        
        # 游戏状态
        self.selected_square = None
        self.valid_moves = []
        self.human_turn = True  # 默认人类先走（白方）
        self.game_over = False
        self.winner = None
        self.move_history = []
        self.ai_thinking = False
        self.animation_progress = 0
        self.animating_move = None
        
        # 更精美的颜色定义 - 国际象棋经典配色
        self.colors = {
            'white_square': (240, 217, 181),  # 浅木色
            'black_square': (181, 136, 99),   # 深木色
            'highlight': (255, 255, 0, 128),  # 高亮黄色
            'valid_move': (100, 200, 100, 150), # 绿色有效移动
            'selected': (220, 50, 50, 150),   # 红色选中
            'text': (50, 50, 50),            # 文本颜色
            'background': (220, 220, 220),   # 背景色
            'sidebar': (245, 245, 245),      # 侧边栏颜色
            'button': (100, 150, 200),       # 按钮颜色
            'button_hover': (120, 170, 220), # 按钮悬停
            'button_text': (255, 255, 255),  # 按钮文字
            'white_piece': (255, 255, 240),  # 白色棋子
            'black_piece': (50, 50, 50),     # 黑色棋子
            'shadow': (0, 0, 0, 50)          # 阴影效果
        }
        
        # 创建按钮区域
        self.buttons = {
            'restart': pygame.Rect(screen_width - 180, 100, 150, 40),
            'undo': pygame.Rect(screen_width - 180, 160, 150, 40),
            'settings': pygame.Rect(screen_width - 180, 220, 150, 40)
        }
        
        # 预计算棋盘格子的渐变和纹理
        self.board_squares = self._precompute_board_squares()
    
    def _precompute_board_squares(self):
        """
        预计算棋盘格子，添加渐变和纹理效果
        """
        squares = []
        for row in range(8):
            row_squares = []
            for col in range(8):
                # 创建一个带有渐变效果的格子
                square_surface = pygame.Surface((self.square_size, self.square_size))
                color = self.colors['white_square'] if (row + col) % 2 == 0 else self.colors['black_square']
                
                # 创建渐变
                for y in range(self.square_size):
                    # 从上到下的轻微渐变
                    intensity = 0.9 + 0.1 * (y / self.square_size)
                    r = min(255, int(color[0] * intensity))
                    g = min(255, int(color[1] * intensity))
                    b = min(255, int(color[2] * intensity))
                    pygame.draw.line(square_surface, (r, g, b), (0, y), (self.square_size, y))
                
                # 添加细微的木纹效果
                if (row + col) % 2 == 1:  # 只在深色格子上添加
                    for i in range(5):
                        start_y = np.random.randint(self.square_size)
                        end_y = start_y + np.random.randint(-10, 10)
                        start_x = 0
                        end_x = self.square_size
                        # 浅棕色的木纹
                        line_color = (min(255, color[0] + 20), min(255, color[1] + 20), min(255, color[2] + 20))
                        pygame.draw.line(square_surface, line_color, (start_x, start_y), (end_x, end_y), 1)
                
                row_squares.append(square_surface)
            squares.append(row_squares)
        return squares

    def run(self):
        """
        运行游戏主循环
        """
        import threading
        clock = pygame.time.Clock()
        
        while True:
            # 处理事件
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    self.handle_mouse_click(event.pos)
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_r:  # 按R键重置游戏
                        self.reset_game()
                    elif event.key == pygame.K_u:  # 按U键撤销移动
                        self.undo_move()
            
            # AI回合处理
            if not self.game_over and not self.human_turn and not self.ai_thinking and not self.animating_move:
                self.ai_thinking = True
                self._draw_game_state()
                self.draw_message("AI正在思考...")
                pygame.display.flip()
                
                # 在单独的线程中运行AI思考，避免界面冻结
                threading.Thread(target=self.ai_move).start()
            
            # 在AI对战模式下，如果游戏未结束且轮到人类回合（实际上是另一个AI），则自动执行
            if self.ai_vs_ai and self.human_turn and not self.game_over and not self.ai_thinking and not self.animating_move:
                self.human_turn = False  # 临时切换到AI回合
                self.ai_thinking = True
                threading.Thread(target=self.ai_move).start()
            
            # 更新动画
            if self.animating_move:
                self.animation_progress += 0.15  # 动画速度
                if self.animation_progress >= 1.0:
                    self.animating_move = None
                    self.animation_progress = 0
                    self.human_turn = False
            
            # 绘制游戏状态
            if not self.ai_thinking:
                self._draw_game_state()
                
                if self.game_over:
                    self.draw_game_over()
                
                pygame.display.flip()
            
            clock.tick(60)  # 提高帧率到60fps
            
    def _draw_game_state(self):
        """
        绘制完整的游戏状态
        """
        # 绘制背景
        self.screen.fill(self.colors['background'])
        
        # 绘制侧边栏
        sidebar_rect = pygame.Rect(self.screen_width - 250, 0, 250, self.screen_height)
        pygame.draw.rect(self.screen, self.colors['sidebar'], sidebar_rect)
        pygame.draw.line(self.screen, (200, 200, 200), (sidebar_rect.left, 0), (sidebar_rect.left, self.screen_height), 2)
        
        # 绘制标题
        title = self.title_font.render("智能象棋游戏", True, self.colors['text'])
        self.screen.blit(title, (self.screen_width - 220, 30))
        
        # 绘制按钮
        self._draw_buttons()
        
        # 绘制棋盘和棋子
        self.draw_board()
        
        # 绘制移动棋子动画
        if self.animating_move:
            self._draw_move_animation()
        else:
            self.draw_pieces()
        
        # 绘制移动历史
        self.draw_move_history()
        
        # 绘制当前回合指示
        self._draw_turn_indicator()
    
    def _draw_buttons(self):
        """
        绘制UI按钮
        """
        # 获取鼠标位置
        mouse_pos = pygame.mouse.get_pos()
        
        # 绘制按钮
        for button_name, rect in self.buttons.items():
            # 检查是否悬停
            color = self.colors['button_hover'] if rect.collidepoint(mouse_pos) else self.colors['button']
            pygame.draw.rect(self.screen, color, rect, border_radius=5)
            pygame.draw.rect(self.screen, (80, 130, 180), rect, 2, border_radius=5)
            
            # 按钮文本
            button_text = {}
            button_text['restart'] = "重新开始 (R)"
            button_text['undo'] = "撤销移动 (U)"
            button_text['settings'] = "设置"
            
            text_surface = self.small_font.render(button_text[button_name], True, self.colors['button_text'])
            text_rect = text_surface.get_rect(center=rect.center)
            self.screen.blit(text_surface, text_rect)
    
    def _draw_turn_indicator(self):
        """
        绘制当前回合指示器
        """
        indicator_x = self.board_offset_x
        indicator_y = self.board_offset_y - 40
        indicator_width = self.board_size
        indicator_height = 30
        
        # 绘制背景
        pygame.draw.rect(self.screen, self.colors['sidebar'], 
                        (indicator_x, indicator_y, indicator_width, indicator_height), 
                        border_radius=15)
        pygame.draw.rect(self.screen, (200, 200, 200), 
                        (indicator_x, indicator_y, indicator_width, indicator_height), 
                        2, border_radius=15)
        
        # 显示当前回合
        turn_text = "白方回合" if self.game.board.turn == chess.WHITE else "黑方回合"
        player_text = "（您的回合）" if (self.game.board.turn == chess.WHITE and self.human_turn) or \
                                     (self.game.board.turn == chess.BLACK and not self.human_turn) else "（AI回合）"
        
        text = f"{turn_text} {player_text}"
        text_surface = self.font.render(text, True, self.colors['text'])
        text_rect = text_surface.get_rect(center=(indicator_x + indicator_width//2, indicator_y + indicator_height//2))
        self.screen.blit(text_surface, text_rect)
    
    def _draw_move_animation(self):
        """
        绘制棋子移动动画
        """
        start_square, end_square, piece = self.animating_move
        
        # 计算起始和结束位置
        start_col = chess.square_file(start_square)
        start_row = chess.square_rank(start_square)
        end_col = chess.square_file(end_square)
        end_row = chess.square_rank(end_square)
        
        start_x = self.board_offset_x + start_col * self.square_size + self.square_size // 2
        start_y = self.board_offset_y + (7 - start_row) * self.square_size + self.square_size // 2
        end_x = self.board_offset_x + end_col * self.square_size + self.square_size // 2
        end_y = self.board_offset_y + (7 - end_row) * self.square_size + self.square_size // 2
        
        # 使用缓动函数使动画更自然
        t = self.animation_progress
        ease_t = 0.5 * (1 - math.cos(math.pi * t))  # 缓动函数
        
        # 计算当前位置
        current_x = start_x + (end_x - start_x) * ease_t
        current_y = start_y + (end_y - start_y) * ease_t
        
        # 绘制除了正在移动的棋子外的所有棋子
        for square, p in self.game.board.piece_map().items():
            if square != start_square:
                self._draw_single_piece(square, p)
        
        # 绘制正在移动的棋子（稍微放大以突出显示）
        self._draw_single_piece_at_position(current_x, current_y, piece, scale=1.1 + 0.1 * math.sin(math.pi * t))
    
    def handle_mouse_click(self, pos):
        """
        处理鼠标点击事件
        参数：
            pos: 鼠标点击位置
        """
        # 检查是否点击了按钮
        for button_name, rect in self.buttons.items():
            if rect.collidepoint(pos):
                if button_name == 'restart':
                    self.reset_game()
                elif button_name == 'undo':
                    self.undo_move()
                elif button_name == 'settings':
                    # 设置按钮功能（可扩展）
                    pass
                return
        
        # 如果游戏结束或AI思考中或动画播放中，不处理棋盘点击
        if self.game_over or self.ai_thinking or self.animating_move:
            return
            
        # 如果不是人类回合，不处理棋盘点击
        if not self.human_turn:
            return
        
        # 计算点击的棋盘位置
        x, y = pos
        col = (x - self.board_offset_x) // self.square_size
        row = 7 - (y - self.board_offset_y) // self.square_size  # 翻转Y轴
        
        # 检查是否在棋盘范围内
        if 0 <= col < 8 and 0 <= row < 8:
            square = chess.square(col, row)
            piece = self.game.board.piece_at(square)
            
            # 如果已经选择了一个棋子
            if self.selected_square is not None:
                # 重要：添加取消选择功能 - 点击已选中的棋子会取消选择
                if self.selected_square == square:
                    self.selected_square = None
                    self.valid_moves = []
                    return
                
                # 尝试移动
                move_uci = chess.square_name(self.selected_square) + chess.square_name(square)
                try:
                    move = chess.Move.from_uci(move_uci)
                    
                    if move in self.game.board.legal_moves:
                        # 保存移动信息用于动画
                        moving_piece = self.game.board.piece_at(self.selected_square)
                        self.animating_move = (self.selected_square, square, moving_piece)
                        
                        # 执行移动
                        success, _, done = self.game.make_move(move)
                        if success:
                            self.move_history.append(move)
                            self.selected_square = None
                            self.valid_moves = []
                            
                            if done:
                                self.animation_progress = 1.0  # 立即完成动画
                                self.animating_move = None
                                self.game_over = True
                                self.winner = self.game.get_winner()
                    else:
                        # 如果点击了另一个己方棋子，则选择新棋子
                        if piece and piece.color == self.game.board.turn:
                            self.selected_square = square
                            self.valid_moves = self.get_valid_moves(square)
                        else:
                            # 无效移动，保持原选择
                            pass
                except ValueError:
                    # 无效的移动格式，检查是否点击了己方其他棋子
                    if piece and piece.color == self.game.board.turn:
                        self.selected_square = square
                        self.valid_moves = self.get_valid_moves(square)
                    else:
                        # 无效点击，保持原选择
                        pass
            else:
                # 选择一个棋子
                if piece and piece.color == self.game.board.turn:
                    self.selected_square = square
                    self.valid_moves = self.get_valid_moves(square)
                else:
                    self.selected_square = None
                    self.valid_moves = []
    
    def get_valid_moves(self, square):
        """
        获取选定棋子的所有合法移动
        参数：
            square: 选定的棋盘位置
        返回：
            valid_moves: 合法移动的目标位置列表
        """
        valid_moves = []
        for move in self.game.board.legal_moves:
            if move.from_square == square:
                valid_moves.append(move.to_square)
        return valid_moves
    
    def ai_move(self):
        """
        AI执行移动
        """
        # 调用AI玩家函数获取移动
        if self.ai_player:
            move = self.ai_player(self.game)
            
            if move:
                # 执行移动
                success, _, done = self.game.make_move(move)
                if success:
                    self.move_history.append(move)
                    
                    if done:
                        self.game_over = True
                        self.winner = self.game.get_winner()
                    else:
                        # 切换回合
                        self.human_turn = True
        else:
            # 如果没有AI玩家，随机选择一个合法移动
            legal_moves = list(self.game.board.legal_moves)
            if legal_moves:
                move = legal_moves[np.random.randint(len(legal_moves))]
                success, _, done = self.game.make_move(move)
                if success:
                    self.move_history.append(move)
                    
                    if done:
                        self.game_over = True
                        self.winner = self.game.get_winner()
                    else:
                        self.human_turn = True
        
        self.ai_thinking = False
    
    def draw_board(self):
        """
        绘制棋盘
        """
        # 绘制棋盘阴影
        shadow_offset = 5
        pygame.draw.rect(self.screen, (0, 0, 0, 50), 
                        (self.board_offset_x + shadow_offset, 
                         self.board_offset_y + shadow_offset, 
                         self.board_size, self.board_size), 
                        border_radius=5)
        
        # 绘制棋盘背景
        pygame.draw.rect(self.screen, (210, 210, 210), 
                        (self.board_offset_x, self.board_offset_y, 
                         self.board_size, self.board_size), 
                        border_radius=5)
        
        # 绘制棋盘格子（使用预计算的带纹理的格子）
        for row in range(8):
            for col in range(8):
                x = self.board_offset_x + col * self.square_size
                y = self.board_offset_y + (7 - row) * self.square_size  # 翻转Y轴
                self.screen.blit(self.board_squares[row][col], (x, y))
                
                # 绘制坐标标签
                if col == 0:
                    # 确保文本颜色与背景形成对比
                    text_color = (50, 50, 50) if (row + col) % 2 == 0 else (240, 240, 240)
                    label = self.small_font.render(str(8 - row), True, text_color)
                    self.screen.blit(label, (x + 5, y + 5))
                if row == 7:
                    text_color = (50, 50, 50) if (row + col) % 2 == 0 else (240, 240, 240)
                    label = self.small_font.render(chr(ord('a') + col), True, text_color)
                    self.screen.blit(label, (x + self.square_size - 20, y + self.square_size - 25))
        
        # 高亮显示选中的棋子
        if self.selected_square is not None:
            col = chess.square_file(self.selected_square)
            row = chess.square_rank(self.selected_square)
            x = self.board_offset_x + col * self.square_size
            y = self.board_offset_y + (7 - row) * self.square_size  # 翻转Y轴
            
            # 创建更好看的选中效果
            highlight = pygame.Surface((self.square_size, self.square_size), pygame.SRCALPHA)
            # 中心半透明，边缘更亮
            for radius in range(self.square_size // 2, 0, -1):
                alpha = int(self.colors['selected'][3] * (1 - radius / (self.square_size // 2)))
                pygame.draw.circle(highlight, 
                                  (self.colors['selected'][0], 
                                   self.colors['selected'][1], 
                                   self.colors['selected'][2], 
                                   alpha), 
                                  (self.square_size // 2, self.square_size // 2), radius)
            self.screen.blit(highlight, (x, y))
        
        # 高亮显示合法移动
        for square in self.valid_moves:
            col = chess.square_file(square)
            row = chess.square_rank(square)
            x = self.board_offset_x + col * self.square_size
            y = self.board_offset_y + (7 - row) * self.square_size  # 翻转Y轴
            
            # 检查目标位置是否有对方棋子
            target_piece = self.game.board.piece_at(square)
            
            if target_piece and target_piece.color != self.game.board.turn:
                # 吃子高亮：更大的圆圈
                highlight = pygame.Surface((self.square_size, self.square_size), pygame.SRCALPHA)
                # 环形高亮
                pygame.draw.circle(highlight, self.colors['valid_move'], 
                                  (self.square_size // 2, self.square_size // 2), 
                                  self.square_size // 3, self.square_size // 6)
                self.screen.blit(highlight, (x, y))
            else:
                # 普通移动高亮
                highlight = pygame.Surface((self.square_size, self.square_size), pygame.SRCALPHA)
                # 小点高亮
                pygame.draw.circle(highlight, self.colors['valid_move'], 
                                  (self.square_size // 2, self.square_size // 2), 
                                  self.square_size // 10)
                self.screen.blit(highlight, (x, y))
    
    def _draw_single_piece(self, square, piece, scale=1.0):
        """
        绘制单个棋子
        参数：
            square: 棋盘位置
            piece: 棋子对象
            scale: 缩放比例
        """
        col = chess.square_file(square)
        row = chess.square_rank(square)
        center_x = self.board_offset_x + col * self.square_size + self.square_size // 2
        center_y = self.board_offset_y + (7 - row) * self.square_size + self.square_size // 2
        
        self._draw_single_piece_at_position(center_x, center_y, piece, scale)
    
    def _draw_single_piece_at_position(self, center_x, center_y, piece, scale=1.0):
        """
        在指定位置绘制单个棋子
        参数：
            center_x, center_y: 棋子中心位置
            piece: 棋子对象
            scale: 缩放比例
        """
        # 定义棋子符号 - 使用简单清晰的字母符号，确保易辨识
        basic_symbols = {
            chess.PAWN: 'P',
            chess.KNIGHT: 'N',
            chess.BISHOP: 'B',
            chess.ROOK: 'R',
            chess.QUEEN: 'Q',
            chess.KING: 'K'
        }
        
        # 获取棋子信息
        piece_type = piece.piece_type
        piece_color = piece.color
        
        # 使用大写字母表示白棋，小写字母表示黑棋
        basic_symbol = basic_symbols.get(piece_type, '?')
        if piece_color == chess.BLACK:
            basic_symbol = basic_symbol.lower()
        
        # 计算半径 - 增大棋子尺寸以提高可见度
        radius = int(self.square_size * 0.45 * scale)  # 增大12.5%
        
        # 绘制阴影
        shadow_offset = 3
        pygame.draw.circle(self.screen, (0, 0, 0, 80), 
                          (center_x + shadow_offset, center_y + shadow_offset), 
                          radius)
        
        # 简化棋子绘制，使用纯色圆代替渐变以提高对比度
        if piece_color == chess.WHITE:
            # 白色棋子使用白色底色和黑色边框
            pygame.draw.circle(self.screen, (255, 255, 255), 
                              (center_x, center_y), radius)
            pygame.draw.circle(self.screen, (0, 0, 0), 
                              (center_x, center_y), radius, 2)
        else:
            # 黑色棋子使用黑色底色和白色边框
            pygame.draw.circle(self.screen, (50, 50, 50), 
                              (center_x, center_y), radius)
            pygame.draw.circle(self.screen, (255, 255, 255), 
                              (center_x, center_y), radius, 2)
        
        # 绘制棋子符号 - 使用更大、更粗的字体
        text_color = (0, 0, 0) if piece_color == chess.WHITE else (255, 255, 255)
        font_size = int(self.square_size * 0.8 * scale)  # 增大字体大小
        
        # 尝试多种字体以确保兼容性
        font_names = ["Arial", "SimHei", "Microsoft YaHei", "Times New Roman"]
        font = None
        
        for font_name in font_names:
            try:
                font = pygame.font.SysFont(font_name, font_size, bold=True)
                break
            except:
                continue
        
        if not font:
            font = pygame.font.Font(None, font_size)  # 使用默认字体
        
        # 增加文字描边使文字更清晰
        # 先绘制文字的黑色轮廓
        text_surface = font.render(basic_symbol, True, (0, 0, 0))
        for dx, dy in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
            self.screen.blit(text_surface, (center_x - text_surface.get_width()//2 + dx, 
                                           center_y - text_surface.get_height()//2 + dy))
        
        # 再绘制文字本身
        text_surface = font.render(basic_symbol, True, text_color)
        text_rect = text_surface.get_rect(center=(center_x, center_y))
        self.screen.blit(text_surface, text_rect)
    
    def draw_pieces(self):
        """
        绘制所有棋子
        """
        for square, piece in self.game.board.piece_map().items():
            self._draw_single_piece(square, piece)
    
    def draw_move_history(self):
        """
        绘制移动历史
        """
        # 在侧边栏显示移动历史
        history_title = self.font.render("移动历史", True, self.colors['text'])
        self.screen.blit(history_title, (self.screen_width - 220, 300))
        
        # 创建滚动区域
        history_area = pygame.Rect(self.screen_width - 230, 340, 210, self.screen_height - 400)
        pygame.draw.rect(self.screen, (230, 230, 230), history_area)
        pygame.draw.rect(self.screen, (200, 200, 200), history_area, 1)
        
        # 格式化历史文本
        history_lines = []
        for i, move in enumerate(self.move_history):
            if i % 2 == 0:
                # 新的一轮
                turn_num = i // 2 + 1
                history_lines.append(f"{turn_num:2d}. {move.uci():6s}")
            else:
                # 继续当前轮
                if history_lines:
                    history_lines[-1] += f" {move.uci():6s}"
        
        # 绘制历史记录，支持滚动查看（简单版本）
        visible_lines = min(15, len(history_lines))  # 最多显示15行
        start_line = max(0, len(history_lines) - visible_lines)
        
        for i, line in enumerate(history_lines[start_line:start_line + visible_lines]):
            y_pos = history_area.y + 10 + i * 25
            text_surface = self.small_font.render(line, True, self.colors['text'])
            self.screen.blit(text_surface, (history_area.x + 10, y_pos))
    
    def draw_game_over(self):
        """
        绘制游戏结束信息
        """
        # 半透明背景
        overlay = pygame.Surface((self.screen_width, self.screen_height), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 128))  # 半透明黑色
        self.screen.blit(overlay, (0, 0))
        
        # 胜利消息框
        box_width = 400
        box_height = 200
        box_x = (self.screen_width - box_width) // 2
        box_y = (self.screen_height - box_height) // 2
        
        # 绘制圆角矩形消息框
        pygame.draw.rect(self.screen, (240, 240, 240), 
                        (box_x, box_y, box_width, box_height), 
                        border_radius=10)
        pygame.draw.rect(self.screen, (200, 200, 200), 
                        (box_x, box_y, box_width, box_height), 
                        2, border_radius=10)
        
        # 胜利消息
        if self.winner == 1:
            message = "白方胜利！"
            color = (255, 215, 0)  # 金色
        elif self.winner == -1:
            message = "黑方胜利！"
            color = (50, 50, 50)  # 黑色
        else:
            message = "和棋！"
            color = (128, 128, 128)  # 灰色
        
        # 绘制标题
        title_surface = self.title_font.render(message, True, color)
        title_rect = title_surface.get_rect(center=(self.screen_width // 2, box_y + 50))
        self.screen.blit(title_surface, title_rect)
        
        # 绘制提示信息
        instruction1 = "按R键或点击'重新开始'按钮重新开始"
        instruction2 = "按U键或点击'撤销移动'按钮撤销上一步"
        
        text1_surface = self.small_font.render(instruction1, True, self.colors['text'])
        text1_rect = text1_surface.get_rect(center=(self.screen_width // 2, box_y + 100))
        self.screen.blit(text1_surface, text1_rect)
        
        text2_surface = self.small_font.render(instruction2, True, self.colors['text'])
        text2_rect = text2_surface.get_rect(center=(self.screen_width // 2, box_y + 130))
        self.screen.blit(text2_surface, text2_rect)
    
    def draw_message(self, message):
        """
        绘制消息
        参数：
            message: 要显示的消息
        """
        # 半透明背景
        msg_bg_width = 300
        msg_bg_height = 40
        msg_bg_x = (self.screen_width - msg_bg_width) // 2
        msg_bg_y = self.screen_height - 70
        
        msg_bg = pygame.Surface((msg_bg_width, msg_bg_height), pygame.SRCALPHA)
        msg_bg.fill((255, 255, 255, 200))
        self.screen.blit(msg_bg, (msg_bg_x, msg_bg_y))
        
        # 消息文本
        text_surface = self.font.render(message, True, self.colors['text'])
        text_rect = text_surface.get_rect(center=(self.screen_width // 2, self.screen_height - 50))
        self.screen.blit(text_surface, text_rect)
        
        # 边框
        pygame.draw.rect(self.screen, (200, 200, 200), 
                        (msg_bg_x, msg_bg_y, msg_bg_width, msg_bg_height), 
                        1, border_radius=5)
    
    def reset_game(self):
        """
        重置游戏
        """
        self.game.reset()
        self.selected_square = None
        self.valid_moves = []
        self.game_over = False
        self.winner = None
        self.move_history = []
        # 在AI对战模式下，随机决定谁先走
        if self.ai_vs_ai:
            import random
            self.human_turn = random.choice([True, False])
        else:
            self.human_turn = True
        self.ai_thinking = False
        self.animating_move = None
        self.animation_progress = 0
    
    def undo_move(self):
        """
        撤销上一步移动
        """
        # 停止动画
        self.animating_move = None
        self.animation_progress = 0
        
        if self.game.undo_move():
            if self.move_history:
                self.move_history.pop()
            self.game_over = False
            self.winner = None
            self.selected_square = None
            self.valid_moves = []
            self.ai_thinking = False
            self.human_turn = not self.human_turn  # 切换回合