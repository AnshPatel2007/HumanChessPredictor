const FILES = "abcdefgh";
const PIECES = {k: "king", q: "queen", r: "rook", b: "bishop", n: "knight", p: "pawn"};

export const COLORS = {rose: "#ed86be", gold: "#eebc68", cyan: "#62cbf1", green: "#a9d574", lilac: "#ae9cf8"};

export function pieceName(code) {
  return `${code === code.toUpperCase() ? "White" : "Black"} ${PIECES[code.toLowerCase()]}`;
}

export function pieceElement(code) {
  const element = document.createElement("span");
  element.className = "piece" + (code === code.toUpperCase() ? " white" : "");
  element.setAttribute("aria-hidden", "true");
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const shape = document.createElementNS(svg.namespaceURI, "use");
  shape.setAttribute("href", "/pieces.svg#" + code);
  svg.append(shape);
  element.append(svg);
  return element;
}

function piecesOf(fen) {
  const output = {};
  for (const [row, rank] of fen.split(" ")[0].split("/").entries()) {
    let column = 0;
    for (const value of rank) {
      if (/\d/.test(value)) column += Number(value);
      else output[FILES[column++] + (8 - row)] = value;
    }
  }
  return output;
}

export class Board {
  constructor(grid, canvas, handlers) {
    this.grid = grid;
    this.canvas = canvas;
    this.handlers = handlers;
    this.buttons = new Map();
    this.painted = new Map();
    this.selected = null;
    this.preview = null;
    this.gesture = null;
    this.floating = null;
    this.focused = "a8";
    grid.addEventListener("pointerdown", (event) => this.down(event));
    grid.addEventListener("pointermove", (event) => this.drag(event));
    grid.addEventListener("pointerup", (event) => this.up(event));
    const endGesture = (event) => {
      if (event.pointerId !== this.gesture?.id) return;
      this.cancel();
      this.paintSquares();
    };
    grid.addEventListener("pointercancel", endGesture);
    grid.addEventListener("lostpointercapture", endGesture);
    grid.addEventListener("contextmenu", (event) => event.preventDefault());
    grid.addEventListener("focusin", (event) => {
      const square = event.target.closest(".square")?.dataset.square;
      if (square) {
        if (this.buttons.has(this.focused)) this.buttons.get(this.focused).tabIndex = -1;
        this.focused = square;
        event.target.tabIndex = 0;
      }
    });
    grid.addEventListener("keydown", (event) => {
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      const delta = {ArrowUp: -8, ArrowDown: 8, ArrowLeft: -1, ArrowRight: 1}[event.key];
      if (!delta) return;
      event.preventDefault();
      event.stopPropagation();
      const index = this.order.indexOf(this.focused);
      if ((delta === -1 && index % 8 === 0) || (delta === 1 && index % 8 === 7)) return;
      const next = this.order[index + delta];
      if (next) this.buttons.get(next).focus();
    });
    grid.addEventListener("click", (event) => {
      const square = event.target.closest(".square")?.dataset.square;
      if (square && event.detail === 0) this.choose(square);
    });
    new ResizeObserver(() => {
      this.grid.style.setProperty("--piece-size", Math.max(19, this.grid.clientWidth / 8 * .82) + "px");
      this.draw();
    }).observe(grid);
  }

  squares() {
    const files = this.state.flip ? [...FILES].reverse() : [...FILES];
    const ranks = this.state.flip ? "12345678" : "87654321";
    return [...ranks].flatMap((rank) => files.map((file) => file + rank));
  }

  set(state) {
    const before = this.state;
    const changed = !this.state || this.state.key !== state.key || this.state.flip !== state.flip;
    if (changed) for (const animation of this.pieceMotion ?? []) animation.cancel();
    if (changed) {
      this.selected = null;
      this.preview = null;
      this.cancel();
      this.pieces = piecesOf(state.node.fen);
    }
    const reorient = !this.state || this.state.flip !== state.flip;
    this.state = state;
    if (reorient) this.makeSquares();
    this.paintSquares();
    if (before && !reorient && changed) {
      if (state.parentKey === before.key) this.animateMove(state.node.move.uci, false, before.node.fen);
      else if (before.parentKey === state.key) this.animateMove(before.node.move.uci, true, before.node.fen);
    }
    if (before && before.node.fen !== state.node.fen) this.drop = null;
  }

  animateMove(uci, reverse, oldFen) {
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const from = uci.slice(0, 2), to = uci.slice(2, 4);
    const routes = [[from, to]];
    const king = this.pieces[reverse ? from : to];
    if (king?.toLowerCase() === "k" && from[0] === "e" && ["c", "g"].includes(to[0]) && from[1] === to[1]) {
      routes.push(to[0] === "c" ? ["a" + from[1], "d" + from[1]] : ["h" + from[1], "f" + from[1]]);
    }
    this.pieceMotion = [];
    const step = this.grid.clientWidth / 8;
    for (const [index, [source, target]] of routes.entries()) {
      if (!index && !reverse && this.drop?.fen === oldFen && this.drop.uci === uci.slice(0, 4)) continue;
      const start = this.order.indexOf(reverse ? target : source);
      const finish = this.order.indexOf(reverse ? source : target);
      const piece = this.buttons.get(this.order[finish])?.querySelector(".piece");
      if (!piece || start < 0) continue;
      const x = (start % 8 - finish % 8) * step;
      const y = (Math.floor(start / 8) - Math.floor(finish / 8)) * step;
      this.pieceMotion.push(piece.animate([
        {transform: "translate(" + x + "px,calc(" + y + "px - 2%))"},
        {transform: "translateY(-2%)"},
      ], {duration: 180, easing: "cubic-bezier(.2,.65,.3,1)"}));
    }
  }

  makeSquares() {
    this.order = this.squares();
    const focused = this.grid.contains(document.activeElement);
    if (!this.buttons.size) {
      this.focused = this.order[0];
      for (const [index, square] of this.order.entries()) {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "square" + ((Math.floor(index / 8) + index % 8) % 2 ? " dark" : "");
        button.dataset.square = square;
        button.tabIndex = square === this.focused ? 0 : -1;
        this.buttons.set(square, button);
      }
    }
    this.grid.append(...this.order.map((square) => this.buttons.get(square)));
    if (focused) this.buttons.get(this.focused)?.focus({preventScroll: true});
  }

  setPreview(move) {
    if (move === this.preview) return;
    this.preview = move;
    this.paintSquares();
  }

  paintSquares() {
    if (!this.state) return;
    const {node, layers, coordinates} = this.state;
    const lastMove = layers.last ? node.move?.uci : null;
    const from = lastMove?.slice(0, 2), to = lastMove?.slice(2, 4);
    const previewFrom = this.preview?.slice(0, 2), previewTo = this.preview?.slice(2, 4);
    const legal = new Set(node.legal.filter((move) => move.slice(0, 2) === this.selected).map((move) => move.slice(2, 4)));
    const enPassant = this.pieces[this.selected]?.toLowerCase() === "p" ? node.fen.split(" ")[3] : null;
    this.grid.classList.toggle("annotating", this.state.annotating);
    for (const [index, square] of this.order.entries()) {
      const button = this.buttons.get(square);
      const piece = this.pieces[square];
      const ghostCode = square === previewTo && this.pieces[previewFrom];
      const destination = legal.has(square);
      const capture = destination && Boolean(piece || square === enPassant);
      const rank = coordinates && index % 8 === 0, file = coordinates && index >= 56;
      const signature = JSON.stringify([piece, ghostCode, destination, capture, rank, file]);
      button.classList.toggle("last", square === from || square === to);
      button.classList.toggle("checked", square === node.check);
      button.classList.toggle("chosen", square === this.selected);
      button.classList.toggle("hover-target", square === previewTo);
      button.classList.toggle("dragged", Boolean(this.gesture?.dragging && this.gesture.square === square && !this.gesture.note));
      if (signature === this.painted.get(square)) continue;
      this.painted.set(square, signature);
      const children = [];
      if (piece) children.push(pieceElement(piece));
      if (!piece && ghostCode) {
        const ghost = pieceElement(ghostCode);
        ghost.classList.add("ghost");
        children.push(ghost);
      }
      if (destination) {
        const dot = document.createElement("span");
        dot.className = capture ? "legal-dot capture" : "legal-dot";
        children.push(dot);
      }
      for (const [shown, kind, value] of [[rank, "rank", square[1]], [file, "file", square[0]]]) {
        if (!shown) continue;
        const label = document.createElement("span");
        label.className = "coord " + kind;
        label.textContent = value;
        label.setAttribute("aria-hidden", "true");
        children.push(label);
      }
      button.replaceChildren(...children);
      button.setAttribute("aria-label", [square, piece && pieceName(piece), destination && (capture ? "legal capture" : "legal destination")].filter(Boolean).join(", "));
    }
    this.draw();
  }

  squareAt(x, y) {
    const rect = this.grid.getBoundingClientRect();
    const col = Math.floor((x - rect.left) * 8 / rect.width);
    const row = Math.floor((y - rect.top) * 8 / rect.height);
    return col >= 0 && col < 8 && row >= 0 && row < 8 ? this.order[row * 8 + col] : null;
  }

  down(event) {
    if (!this.state || ![0, 2].includes(event.button) || this.gesture) return;
    const square = this.squareAt(event.clientX, event.clientY);
    if (!square) return;
    event.preventDefault();
    this.gesture = {square, startX: event.clientX, startY: event.clientY, id: event.pointerId, note: event.button === 2 || this.state.annotating, dragging: false};
    this.grid.setPointerCapture(event.pointerId);
  }

  drag(event) {
    const gesture = this.gesture;
    if (!gesture || event.pointerId !== gesture.id) return;
    if (!gesture.dragging && Math.hypot(event.clientX - gesture.startX, event.clientY - gesture.startY) > 6) {
      gesture.dragging = true;
      const code = this.pieces[gesture.square];
      if (!gesture.note && code && this.state.node.legal.some((move) => move.startsWith(gesture.square))) {
        this.selected = gesture.square;
        this.floating = pieceElement(code);
        this.floating.classList.add("drag-piece");
        this.floating.style.setProperty("--piece-size", this.grid.style.getPropertyValue("--piece-size"));
        document.body.append(this.floating);
        this.paintSquares();
      }
    }
    if (this.floating) {
      this.floating.style.left = event.clientX + "px";
      this.floating.style.top = event.clientY + "px";
    }
    gesture.current = this.squareAt(event.clientX, event.clientY);
    if (gesture.note) this.draw();
  }

  up(event) {
    const gesture = this.gesture;
    if (!gesture || event.pointerId !== gesture.id) return;
    const square = this.squareAt(event.clientX, event.clientY);
    this.cancel();
    if (square && gesture.note) this.handlers.note(gesture.square, square);
    else if (square && gesture.dragging && gesture.square !== square) {
      this.selected = gesture.square;
      this.choose(square, true);
    } else if (square) {
      this.buttons.get(square).focus({preventScroll: true});
      this.choose(square);
    }
    this.paintSquares();
  }

  cancel() {
    const id = this.gesture?.id;
    this.floating?.remove();
    this.floating = this.gesture = null;
    if (id != null && this.grid.hasPointerCapture(id)) this.grid.releasePointerCapture(id);
  }

  choose(square, dragged = false) {
    if (this.state.annotating) return this.handlers.note(square, square);
    const moves = this.state.node.legal.filter((move) => move.slice(0, 4) === this.selected + square);
    if (moves.length) {
      this.drop = dragged ? {fen: this.state.node.fen, uci: moves[0].slice(0, 4)} : null;
      this.selected = null;
      this.handlers.move(moves);
    } else {
      this.selected = this.selected !== square && this.state.node.legal.some((move) => move.startsWith(square)) ? square : null;
    }
    this.paintSquares();
  }

  draw() {
    if (!this.state) return;
    const size = this.canvas.clientWidth;
    if (!size) return;
    const ratio = Math.min(2, devicePixelRatio || 1);
    const {model, alternatives, engine, layers, notes, color, flip} = this.state;
    const gestureNote = layers.notes && this.gesture?.note && this.gesture.current ? this.gesture.square + this.gesture.current : null;
    const key = JSON.stringify([size, ratio, flip, model, alternatives, engine, layers, notes, color, this.preview, gestureNote]);
    if (this.drawn === key) return;
    this.drawn = key;
    if (this.canvas.width !== Math.round(size * ratio)) this.canvas.width = this.canvas.height = Math.round(size * ratio);
    const ctx = this.canvas.getContext("2d");
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, size, size);
    const enginePath = layers.engine ? engine?.slice(0, 4) : null;
    const overlapping = layers.model && enginePath && model?.slice(0, 4) === enginePath;
    let overlapsAlternative = false;
    if (layers.alternatives) {
      const seen = new Set([model?.slice(0, 4)]);
      for (const move of alternatives) {
        const path = move.slice(0, 4);
        if (seen.has(path)) continue;
        seen.add(path);
        const shared = path === enginePath;
        overlapsAlternative ||= shared;
        this.arrow(ctx, size, move, "#529dd2", shared ? -.13 : 0, false, .65, .6);
      }
    }
    if (layers.model && model) this.arrow(ctx, size, model, "#4da954", overlapping ? -.12 : 0, false, .9);
    if (layers.engine && engine) this.arrow(ctx, size, engine, "#667cc7", overlapping || overlapsAlternative ? .14 : 0, true, .94);
    if (this.preview) this.arrow(ctx, size, this.preview, "#58c8ee", 0, false, .73);
    if (layers.notes) {
      for (const note of notes) this.arrow(ctx, size, note.from + note.to, COLORS[note.color], 0, false, .9);
      if (gestureNote) this.arrow(ctx, size, gestureNote, COLORS[color], 0, false, .62);
    }
  }

  arrow(ctx, size, move, color, offset, dashed, opacity, weight = 1) {
    const step = size / 8;
    const point = (square) => {
      const i = this.order.indexOf(square);
      return i === -1 ? null : [(i % 8 + .5) * step, (Math.floor(i / 8) + .5) * step];
    };
    const from = point(move.slice(0, 2)), to = point(move.slice(2, 4));
    if (!from || !to || !color) return;
    const dx = to[0] - from[0], dy = to[1] - from[1], length = Math.hypot(dx, dy);
    ctx.save();
    ctx.globalAlpha = opacity;
    ctx.lineCap = "round";
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    if (length < .1) {
      ctx.lineWidth = step * .073;
      ctx.beginPath(); ctx.arc(from[0], from[1], step * .40, 0, 2 * Math.PI); ctx.stroke();
      ctx.restore();
      return;
    }
    const ux = dx / length, uy = dy / length;
    const ox = -uy * step * offset, oy = ux * step * offset;
    const a = [from[0] + ux * step * .13 + ox, from[1] + uy * step * .13 + oy];
    const b = [to[0] - ux * step * .23 + ox, to[1] - uy * step * .23 + oy];
    const h = step * .22 * weight, w = step * .13 * weight;
    if (dashed) ctx.setLineDash([step * .10, step * .08]);
    ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(b[0] - ux * h * .7, b[1] - uy * h * .7);
    ctx.lineWidth = step * (dashed ? .068 : .104) * weight;
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath(); ctx.moveTo(...b);
    ctx.lineTo(b[0] - ux * h - uy * w, b[1] - uy * h + ux * w);
    ctx.lineTo(b[0] - ux * h + uy * w, b[1] - uy * h - ux * w);
    ctx.closePath(); ctx.fill();
    ctx.restore();
  }
}
