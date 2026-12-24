# IT-Sicherheitshandbuch — RheinMain Tech GmbH

## Zugriffssteuerung und Authentifizierung

Fuer alle Produktivsysteme, Cloud-Konsolen und internen Repositories gilt eine verpflichtende Multi-Faktor-Authentifizierung (MFA) mittels FIDO2-Hardware-Token. Passwoerter muessen mindestens 16 Zeichen lang sein und ausschliesslich im freigegebenen Unternehmens-Passwortmanager gespeichert werden. Die Weitergabe von Zugangsdaten ist streng untersagt.

## Remote-Zugriff und Netzwerksegmentierung

Mitarbeitende greifen aus dem Homeoffice oder unterwegs ausschliesslich ueber das zertifikatsbasierte WireGuard VPN auf interne Ressourcen zu. Produktivdatenbanken sind vom oeffentlichen Internet isoliert und nur ueber Least-Privilege-Rollen erreichbar.

## Backup, Wiederherstellung und Verfuegbarkeit

Alle kritischen Datenbanken und Dokumentenbestaende werden durch verschluesselte taegliche Offsite-Snapshots gesichert. Fuer Produktionsdienste gelten folgende Wiederherstellungsziele:
- RPO (Recovery Point Objective): maximal 1 Stunde Datenverlust.
- RTO (Recovery Time Objective): vollstaendige Wiederherstellung innerhalb von 4 Stunden.
- Quartalsweise Restore-Tests werden protokolliert und durch das Betriebsteam freigegeben.

## Incident-Response und Eskalation

Sicherheitsvorfaelle der Kritikalitaetsstufe Hoch (z. B. kompromittierte Konten oder Datenabfluss) muessen innerhalb von 30 Minuten an das Security-Operations-Team eskaliert werden. Direkter Notfallkontakt: Herr Thomas Keller, Mobil 0171 5544332, E-Mail secops@rheinmain-tech.example.
