# Prompt: Redesign LAZARUS-BTC ke Gaya Arkham Intelligence

## Konteks Proyek
Saya memiliki platform trading signal bernama "LAZARUS-BTC Signal Intelligence Platform v2.0" dengan data:
- **Pair**: BTC/USDT (Perpetual)
- **Price**: $77,175.66
- **EMA20**: $74,447.74 | **EMA50**: $72,206.09 | **ATR14**: $1,090.49
- **Global MCAP**: $2.85T (+4.07%)
- **Funding Rate**: +0.00004465 | **OI**: -14,191 (turun)
- **Trend**: BULLISH (EMA20 > EMA50, Momentum Kuat)
- **Bias**: LONG
- **Entry Zone**: $77,175.66 - $77,393.76 (Limit Order)
- **SL**: $75,539.93
- **TP1**: $79,629.26 | **TP2**: $81,264.99
- **Leverage**: 5x | **Position Size**: Maks 5% Portfolio
- **Confluence Layers**: Layer 1-4 dengan status active/neutral

## Tujuan
Redesign UI/UX menjadi gaya **Arkham Intelligence** - dark theme profesional dengan data cards, visual hierarchy yang jelas, dan modern trading dashboard aesthetic.

---

## Spesifikasi Desain (WAJIB DIKUTI)

### 1. Color Palette
```css
--arkham-bg: #0a0b0d;           /* Main background */
--arkham-card: #111318;          /* Card background */
--arkham-border: #1e2128;        /* Border color */
--arkham-cyan: #00d4aa;          /* Primary accent */
--arkham-blue: #00b4d8;          /* Secondary accent */
--arkham-green: #22c55e;         /* Bullish/Positive */
--arkham-red: #ef4444;           /* Bearish/SL/Negative */
--arkham-yellow: #f59e0b;        /* Neutral/Warning */
--arkham-text: #f8fafc;          /* Primary text */
--arkham-muted: #94a3b8;         /* Secondary text */
```

### 2. Typography
- Font: Inter, system-ui, sans-serif
- Header: font-semibold, tracking-tight
- Labels: uppercase, tracking-wider, text-xs, text-slate-500
- Values: font-bold untuk angka penting

### 3. Card Styling
```css
.card-arkham {
  background: #111318;
  border: 1px solid #1e2128;
  border-radius: 8px;
  padding: 1rem;
}
.card-arkham:hover {
  border-color: #2a2e36;
}
```

### 4. Status Colors
- **BULLISH/LONG/Active**: #22c55e dengan bg-[#22c55e]/5 dan border-[#22c55e]/20
- **BEARISH/SHORT/SL**: #ef4444 dengan bg-[#ef4444]/5 dan border-[#ef4444]/20
- **NEUTRAL/Warning**: #f59e0b dengan bg-[#f59e0b]/5 dan border-[#f59e0b]/20
- **Primary Accent**: #00d4aa untuk logo, highlights

---

## Struktur Komponen (WAJIB ADA)

### Header
- Logo: Icon BarChart3 dengan gradient bg (cyan to blue)
- Title: "LAZARUS" (gradient text) + "-BTC" (slate-400)
- Subtitle: "Signal Intelligence Platform"
- Badges: "Layer 2-4 Engine", "v2.0"
- Tombol Refresh: bg-[#00d4aa], text-[#0a0b0d], dengan icon RefreshCw

### Section 1: Market Snapshot
**Header**: Icon Globe + "Market Snapshot" + Badge "Metric Now Prev"

**Grid 4 kolom**:
1. **Price Card**: Label "PRICE", value besar, icon TrendingUp, change %
2. **EMA20 Card**: Label "EMA20", value, icon Activity
3. **EMA50 Card**: Label "EMA50", value, icon Activity (blue)
4. **ATR14 Card**: Label "ATR14", value, icon Zap (yellow)

**Grid 3 kolom bawah**:
- Global MCAP dengan badge change%
- Funding Rate dengan badge status
- Open Interest dengan badge status

### Section 2: Trend Analysis
**Header**: Icon TrendingUp + "Trend Analysis" + Badge "BULLISH" (green)

**Layout 2 kolom**:
- **Kiri**: "Key Indicators" dengan list:
  - EMA Structure: EMA20 > EMA50 (green dot)
  - Momentum: Kuat (Bullish) (green dot)
  - Open Interest: Turun -14,191 (yellow dot)
  - Funding Pressure: Kecil (green dot)
  
- **Kanan**: "Analysis Summary" dengan:
  - Summary text box
  - "Kenapa Status = BULLISH?" box (green border) dengan bullet points

### Section 3: Trade Plan & Execution
**Header**: Icon Target + "Trade Plan & Execution"

**Layout 3 kolom**:
- **Kiri**: Pair, Bias (LONG badge), Leverage, Position Size
- **Tengah**: Entry Zone (cyan highlight), Stop Loss (red highlight)
- **Kanan**: TP1, TP2 (green highlights)

### Section 4: Confluence Summary
**Header**: Icon Shield + "Recommendation & Confluence Summary"

**Content**:
- Grid 4 Layer cards dengan status dots (green/yellow/gray)
- Separator line
- 2 kolom bawah:
  - Kesimpulan box dengan badge "Moderate Probability Setup"
  - Masa Berlaku box (cyan border) dengan update info

### Footer
- Copyright: "© 2026 Lazarus-BTC"
- Last Updated timestamp
- Data Refresh interval
- Engine name

---

## Data Formatting Functions (WAJIB ADA)

```typescript
const formatCurrency = (value: number) => {
  return new Intl.NumberFormat('en-US', {
    style: 'currency',
    currency: 'USD',
    minimumFractionDigits: 2,
    maximumFractionDigits: 2
  }).format(value);
};

const formatNumber = (value: number) => {
  return new Intl.NumberFormat('en-US').format(value);
};
```

---

## Icon Requirements (Lucide React)
```typescript
import { 
  Activity, 
  TrendingUp, 
  RefreshCw, 
  Shield, 
  Target, 
  Zap,
  BarChart3,
  Clock,
  AlertTriangle,
  CheckCircle2,
  Layers,
  Cpu,
  Globe
} from 'lucide-react';
```

---

## Animations (Optional tapi direkomendasikan)
```css
@keyframes slide-in {
  from { opacity: 0; transform: translateY(10px); }
  to { opacity: 1; transform: translateY(0); }
}
.animate-slide-in {
  animation: slide-in 0.3s ease-out forwards;
}
```

---

## Responsive Breakpoints
- Mobile: 1 kolom
- Tablet (md): 2 kolom
- Desktop (lg): 3-4 kolom

---

## Checklist Sebelum Deploy
- [ ] Tidak ada unused imports
- [ ] Semua icon sudah di-import dengan benar
- [ ] Format currency dan number berfungsi
- [ ] Semua data ditampilkan dengan benar
- [ ] Warna sesuai palette
- [ ] Cards memiliki border dan background yang benar
- [ ] Badges menggunakan warna status yang tepat
- [ ] Responsive di semua ukuran layar

---

## Output yang Diharapkan
File App.tsx yang sudah direfactor dengan:
1. Full Arkham-style dark theme
2. Semua section terstruktur dengan rapi
3. Data cards dengan visual hierarchy jelas
4. Status indicators dengan colored dots
5. Responsive layout
6. No TypeScript errors
7. No unused imports/variables
