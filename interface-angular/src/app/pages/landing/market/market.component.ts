import { NgTemplateOutlet } from '@angular/common';
import { ChangeDetectionStrategy, Component, inject } from '@angular/core';
import { TranslatePipe } from '@ngx-translate/core';
import { PhotoCreditComponent } from '../../../components/photo-credit/photo-credit.component';
import { PictureComponent } from '../../../components/picture/picture.component';
import { POLES } from '../../../data/landing';
import { PICTURES } from '../../../data/pictures';
import { ArriveDirective } from '../../../motion/arrive.directive';
import { TranslationService } from '../../../services/translation.service';

/**
 * One pole, one kind of goods: the idea behind the whole project. The pictures are hoisted up like the goods, and
 * drift past each other at different speeds like boats.
 */
@Component({
  selector: 'app-market',
  standalone: true,
  imports: [NgTemplateOutlet, TranslatePipe, ArriveDirective, PhotoCreditComponent, PictureComponent],
  templateUrl: './market.component.html',
  styleUrl: './market.component.scss',
  changeDetection: ChangeDetectionStrategy.OnPush,
})
export class MarketComponent {
  readonly i18n = inject(TranslationService);
  readonly pictures = PICTURES;
  readonly poles = POLES;
  readonly photos = [
    PICTURES.poleRoots.photo,
    PICTURES.polePumpkins.photo,
    PICTURES.bananaBoat.photo,
    PICTURES.marketFromAbove.photo,
    PICTURES.dawnMarket.photo,
  ];
}
