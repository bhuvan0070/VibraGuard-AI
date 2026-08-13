# Machine Health Passport Demo

1. Open **Machine Registry** and select/register MACHINE-01.
2. Open **Upload & Analyze**.
3. Upload `demo_machines/MACHINE-01/healthy_reference.csv` as the healthy reference.
4. Upload `demo_machines/MACHINE-01/current_inspection.csv` as a current inspection.
5. The table and deterioration plot show the inspection's RMS deviation from the machine's healthy fingerprint.
6. Repeat with MACHINE-02 using its own healthy/current pair.
7. To demonstrate multiple inspections, select several CSV files at once in the inspection uploader. Each becomes a separate history record.

Important: the healthy and inspection files must belong to the same physical machine and should be reasonably comparable in RPM/load/temperature. These included demo files are synthetic.
