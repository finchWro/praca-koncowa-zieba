# Zasady językowe i komunikacji w repozytorium

## Język projektu: Język polski (Polish)

W całym repozytorium oraz w interakcjach z agentami AI obowiązuje **język polski**:

1. **Komunikacja agenta z użytkownikiem**:
   - Wszystkie odpowiedzi, plany działań, pytania, komunikaty o błędach i podsumowania muszą być formułowane w języku polskim.

2. **Polska struktura repozytorium i nazwy plików**:
   - Notebooki analityczne w `notebooks/` muszą mieć polskie nazwy i prefiks numeryczny:
     - `00_pozyskanie_danych.ipynb`
     - `01_eda.ipynb`
     - `02_przygotowanie_danych.ipynb`
     - `03_modelowanie.ipynb`
     - `04_wyniki_i_wykresy.ipynb`
   - Moduły pomocnicze w `src/` muszą stosować polskie nazwy:
     - `wczytywanie_danych.py` (ładowanie i walidacja)
     - `inzynieria_cech.py` (transformacje i cechy)
     - `modele.py` (definicje estymatorów i pipeline'y)
     - `ewaluacja.py` (metryki, wykresy i walidacja)
   - Rozdziały pracy w `praca/chapters/`:
     - `01_tytulowa.md`, `02_streszczenie.md`, `03_wstep.md`, `04_dane.md`, `05_metodyka.md`, `06_wyniki.md`, `07_dyskusja.md`, `08_wnioski.md`, `09_zalaczniki_i_ai.md`

3. **Dokumentacja i praca pisemna**:
   - Wszystkie rozdziały pracy w `praca/chapters/*.md` oraz docelowy plik `praca/praca_koncowa.docx` muszą być pisane w języku polskim.
   - Wszystkie pliki `README.md` (w katalogu głównym, `praca/`, `data/`) muszą być zredagowane po polsku.

4. **Kod źródłowy, komentarze i docstringi**:
   - Komentarze w kodzie Pythona (`src/`, `notebooks/`) oraz docstringi modułów, klas i funkcji muszą być pisane w języku polskim.
   - Identyfikatory w kodzie powinny zachować spójność z polską terminologią dziedzinową lub przyjętym standardem bibliotek ML.

5. **Wykresy i wizualizacje (`outputs/figures/`)**:
   - Tytuły wykresów, etykiety osi X i Y, legendy oraz wszelkie adnotacje graficzne muszą być w języku polskim.
   - Etykiety liczbowe i daty na osiach oraz adnotacjach muszą stosować polski standard (przecinek dziesiętny, spacja jako separator tysięcy, polskie nazwy miesięcy lub format `DD.MM.RRRR`).

6. **Polski standard zapisu liczb i dat**:
   - **Liczby dziesiętne**: separator przecinkowy `,` (np. `3,14`, `0,985`, `60,5 GHz`), nie kropka (`3.14`); w równaniach LaTeX stosuj zapis `{,}` (np. `$0{,}95$`), aby uniknąć dodatkowego odstępu po przecinku.
   - **Separator tysięcy**: spacja (zalecana niełamliwa spacja) w liczbach pięciocyfrowych i większych (np. `10 000`, `181 697`, `1 000 000`; w tabelach spójnie również w czterocyfrowych dla wyrównania kolumn), nigdy przecinek ani kropka (nie `10,000` ani `10.000`).
   - **Jednostki, procenty i zakresy**: spacja między liczbą a jednostką (np. `60 GHz`, `15 dBm`, `10 m`), znak procentu bez spacji (`95%`) zgodnie z polską typografią (konsekwentnie w całej pracy), zakresy oddzielane półpauzą `–` bez spacji (np. `10–20`, `2020–2026`).
   - **Daty**: w tekście ciągłym forma `dzień miesiąc rok r.` (np. `23 listopada 2026 r.`, dzień bez zera wiodącego, miesiąc w dopełniaczu); w tabelach i na wykresach format `DD.MM.RRRR` (np. `23.11.2026`); zakaz formatów amerykańskich (`MM/DD/YYYY`) i angielskich nazw miesięcy.
   - **Wyjątki techniczne**: kod Pythona, pliki konfiguracyjne (`config.yaml`), dane CSV/JSON, nazwy plików oraz pola techniczne (np. `urldate` w `references.bib`) mogą/muszą używać kropki dziesiętnej i formatu ISO `RRRR-MM-DD`.

7. **Wiadomości zatwierdzeń (Git commit messages)**:
   - Wiadomości commitów muszą być formułowane w języku polskim (np. `feat: dodanie wstępnego czyszczenia danych w 02_przygotowanie_danych.ipynb`).
