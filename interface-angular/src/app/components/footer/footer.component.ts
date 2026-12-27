import { ChangeDetectionStrategy, Component } from '@angular/core';
import { TranslatePipe } from '@ngx-translate/core';
import { PICTURES } from '../../data/pictures';
import { LINKS } from '../../data/school';
import { IconComponent } from '../icon/icon.component';
import { PictureComponent } from '../picture/picture.component';

@Component({
  selector: 'app-footer',
  standalone: true,
  imports: [TranslatePipe, IconComponent, PictureComponent],
  templateUrl: './footer.component.html',
  styleUrl: './footer.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class FooterComponent {
  readonly links = LINKS;
  /** Next to the two logos, which lead to the university and the college as they do in the header. */
  readonly more = [
    { key: 'footer.register', url: LINKS.register },
    { key: 'footer.source', url: LINKS.source },
  ];
  readonly bridge = PICTURES.canThoBridge;
}
