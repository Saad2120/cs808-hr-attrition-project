HR ATTRITION DASHBOARD - Power BI Project (PBIP)
================================================

REQUIREMENTS
- Power BI Desktop for Windows, November 2025 release or newer (free, Microsoft Store).
- On releases older than January 2026, enable the preview features first:
  File > Options and settings > Options > Preview features >
  tick "Power BI Project (.pbip) save option" AND "Store reports using enhanced metadata format (PBIR)",
  and if present "Store semantic model using TMDL format". Restart Power BI Desktop.
  On newer releases these are already on, or the options no longer exist.

OPEN IT (5 steps)
1. Unzip the whole folder somewhere, e.g. C:\Projects\HR_Attrition_Dashboard\
   (keep all files and folders together; do not move the .pbip on its own).
2. Copy WA_Fn-UseC_-HR-Employee-Attrition.csv to C:\Data\
   (or keep it anywhere and change the parameter in step 4).
3. Double-click HRAttrition.pbip.
4. If the CSV is not in C:\Data: Home > Transform data (arrow) > Edit parameters >
   set CsvPath to the full path of the CSV > OK > Apply changes.
5. Click Home > Refresh. The visuals fill with data.
   Save with Ctrl+S (it saves back into the same project folders).

CHECK THE NUMBERS
Compare the cards and bars with Expected_values.txt (Total 1,470; leavers 237; rate 16.1%).

ADD THE KEY INFLUENCERS VISUAL (about 2 minutes, optional)
The Insights page uses three standard charts (stock options, marital status, job level) in place
of Key Influencers, because that AI visual cannot be defined reliably in project files.
To add it yourself:
1. Go to the Insights page. Click an empty spot on the canvas.
2. In the Visualizations pane, click the Key influencers icon (light bulb with bars).
3. Drag HR > Attrition into "Analyze".
4. Drag into "Explain by": OverTime, JobRole, MonthlyIncome, Age, JobLevel, StockOptionLevel,
   Job Satisfaction Level, MaritalStatus, YearsAtCompany.
5. At the top of the visual, set "What influences Attrition to be" = Yes.
6. Resize it over the three small charts at the bottom (or delete them first).

FILES
- HRAttrition.pbip                 open this
- HRAttrition.SemanticModel/       data model (TMDL): table HR, measures, CsvPath parameter
- HRAttrition.Report/              report (PBIR): 3 pages, visuals, custom theme
- WA_Fn-UseC_-HR-Employee-Attrition.csv   IBM HR dataset (fictional data by IBM)
- Expected_values.txt              numbers to check the dashboard against
